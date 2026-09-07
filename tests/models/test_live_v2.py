"""Fault-oriented operational checks, with no network or protected targets."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from powercast.api.live import live_router
from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.protocol import protocol
from powercast.v2.registry import activate, active_release, rollback
from powercast.v2.runtime import LiveStore, identity
from powercast.v2.sources import archive_download
from powercast.v2.worker import Worker


def payload(region="11", origin="2026-09-01T00:00:00+00:00"):
    return {
        "run_id": identity([region, origin]),
        "origin_ts_utc": origin,
        "region_code": region,
        "release_id": "test",
        "predictions": [
            {
                "region_code": region,
                "target_ts_utc": (pd.Timestamp(origin) + pd.Timedelta(hours=h)).isoformat(),
                "prediction_mw": 100.0,
            }
            for h in range(1, 25)
        ],
    }


def observations(value=110.0):
    return pd.DataFrame(
        {
            "region_code": ["11"],
            "target_ts_utc": pd.to_datetime(["2026-09-01T01:00:00Z"]),
            "target_load_mw": [value],
            "target_quality_status": ["complete"],
            "source_cadence_minutes": [15],
        }
    )


def test_forecast_immutability_revisions_and_delayed_evaluation(tmp_path):
    store = LiveStore(tmp_path / "live.db")
    run = payload()
    store.save(run)
    store.ingest(
        observations(),
        retrieved_at="2026-09-01T03:10:00Z",
        source_id="first",
        source_kind="provisional",
    )
    store.evaluate("2026-09-01T03:00:00Z")
    assert not store.evaluations(run["run_id"])
    store.evaluate("2026-09-01T03:11:00Z")
    assert store.evaluations(run["run_id"])[0]["error"] == -10
    store.ingest(
        observations(115),
        retrieved_at="2026-09-02T00:00:00Z",
        source_id="revised",
        source_kind="consolidated",
    )
    store.evaluate("2026-09-02T01:00:00Z")
    assert len(store.evaluations(run["run_id"])) == 2
    assert store.get(run["run_id"]) == run
    with pytest.raises(sqlite3.IntegrityError, match="immutable"), store.connect() as db:
        db.execute("UPDATE forecasts SET payload='{}'")
    earlier = store.observations(
        "2026-09-01T00:00:00Z", "2026-09-01T02:00:00Z", asof="2026-09-01T03:10:00Z"
    )
    assert earlier.empty  # Retrieval exactly at the origin was not before the origin.
    first = store.observations(
        "2026-09-01T00:00:00Z", "2026-09-01T02:00:00Z", asof="2026-09-03T00:00:00Z", first=True
    )
    assert first.target_load_mw.iloc[0] == 110


def test_concurrent_idempotency_and_multiregion_routing(tmp_path):
    store = LiveStore(tmp_path / "live.db")
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(store.save, [payload("11")] * 4 + [payload("53")] * 4))
    assert len(store.latest()) == 2
    assert store.latest("53", 1)[0]["region_code"] == "53"
    altered = {**payload(), "release_id": "different", "run_id": "different"}
    assert store.save(altered)["release_id"] == "test"


def test_backup_restore_and_corruption(tmp_path):
    store = LiveStore(tmp_path / "original.db")
    store.save(payload())
    backup = store.backup(tmp_path / "backup.db")
    restored = LiveStore.restore(backup, tmp_path / "restored.db")
    assert restored.get(payload()["run_id"]) == payload()
    with pytest.raises(ValueError, match="new destination"):
        LiveStore.restore(backup, tmp_path / "restored.db")
    with pytest.raises(ValueError, match="already exists"):
        store.backup(backup)


def test_worker_restart_records_missed_origins_without_backdating(tmp_path):
    worker = Worker(tmp_path)
    worker.store.state("last_origin", "2026-09-01T00:00:00+00:00")
    worker.tick(pd.Timestamp("2026-09-01T04:02:00Z"))
    with worker.store.connect() as db:
        rows = db.execute("SELECT origin,region,status FROM jobs").fetchall()
    assert len(rows) == 4 * 12
    assert {r["status"] for r in rows} == {"missed"}
    assert not worker.store.latest()
    worker.tick(pd.Timestamp("2026-09-01T04:03:00Z"))
    with worker.store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 48


def test_missing_release_is_explicit_failure(tmp_path):
    worker = Worker(tmp_path)
    issue = pd.Timestamp("2026-09-01T00:00:00Z")
    assert worker.issue(issue, now=issue) == []
    health = worker.store.health(issue)
    assert len(health["recent_jobs"]) == 12
    assert {r["status"] for r in health["recent_jobs"]} == {"failed"}


def test_failed_scheduled_fetch_is_not_retried_on_every_tick_or_restart(tmp_path, monkeypatch):
    from powercast.v2 import worker as module

    now = pd.Timestamp("2026-09-01T00:50:00Z")
    calls = []

    def unavailable(**kwargs):
        calls.append(now)
        raise httpx.ConnectError("Source unavailable after bounded HTTP retries")

    monkeypatch.setattr(module, "stamp", lambda: now.isoformat())
    monkeypatch.setattr(module, "fetch_demand", unavailable)
    worker = Worker(tmp_path)
    worker.store.state("last_origin", now.floor("h").isoformat())
    worker.store.state("weather_date", str(now.date()))
    worker.tick(now)
    Worker(tmp_path).tick(now + pd.Timedelta(seconds=1))
    assert len(calls) == 1
    now += pd.Timedelta(hours=1)
    Worker(tmp_path).tick(now)
    assert len(calls) == 2
    with worker.store.connect() as db:
        assert (
            db.execute("SELECT COUNT(*) FROM jobs WHERE status='ingest_failed'").fetchone()[0] == 2
        )


def test_future_placeholders_do_not_establish_freshness(tmp_path):
    store = LiveStore(tmp_path / "live.db")
    frame = observations(np.nan)
    store.ingest(
        frame,
        retrieved_at="2026-09-01T00:00:00Z",
        source_id="placeholder",
        source_kind="provisional",
    )
    assert store.health("2026-09-01T00:30:00Z")["freshness"] == []


def make_release(root, tag):
    directory = root / "registry/releases" / tag
    directory.mkdir(parents=True)
    (directory / "test.txt").write_text(tag)
    value = {
        "files": {"test.txt": sha256_file(directory / "test.txt")},
        "load_availability_hours": 2,
        "horizons": list(range(1, 25)),
        "regions": protocol()["regions"],
        "dependencies": {},
        "status": "experimental_shadow",
    }
    value["release_id"] = identity(value)
    write_json_atomic(value, directory / "manifest.json")
    destination = directory.with_name(value["release_id"])
    directory.rename(destination)
    return destination


def test_atomic_activation_rollback_and_integrity(tmp_path):
    first, second = make_release(tmp_path, "first"), make_release(tmp_path, "second")
    activate(first.name, tmp_path)
    activate(second.name, tmp_path)
    assert activate(second.name, tmp_path)["previous_release_id"] == first.name
    assert active_release(tmp_path)[0] == second
    rollback(tmp_path)
    assert active_release(tmp_path)[0] == first
    (second / "test.txt").write_text("corrupt")
    with pytest.raises(ValueError, match="checksum"):
        activate(second.name, tmp_path)
    assert active_release(tmp_path)[0] == first


def test_download_retry_and_immutable_retrievals(tmp_path):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(503 if len(calls) == 1 else 200, json=[{"x": 1}])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        first, meta = archive_download(
            "https://example.test/source", root=tmp_path, kind="test", client=client
        )
        second, _ = archive_download(
            "https://example.test/source", root=tmp_path, kind="test", client=client
        )
    assert len(calls) == 3
    assert first != second and first.read_bytes() == second.read_bytes()
    assert sha256_file(first) == meta["sha256"]


def test_live_api_without_replay_assets(tmp_path):
    app = FastAPI()
    app.include_router(live_router(tmp_path, tmp_path / "research"))
    with TestClient(app) as client:
        assert client.get("/live/catalog").json()["active_release"] is None
        assert client.get("/live/health").status_code == 200
        assert client.get("/live/forecasts/latest?region=99").status_code == 422
        assert client.get("/live/forecasts/unknown").status_code == 404
        assert client.get("/live/research/catalog").json()["final_evaluation"] is None
        LiveStore(tmp_path / "live.sqlite3").save(payload())
        assert (
            client.get("/live/forecasts/latest?region=11").json()[0]["run_id"]
            == payload()["run_id"]
        )


@pytest.mark.parametrize("missing_region", [None, "53"])
def test_worker_complete_inputs_and_explicit_regional_failure(
    tmp_path, monkeypatch, missing_region
):
    import joblib

    from powercast.data.calendar import build_calendar_day
    from powercast.v2 import worker as module

    issue = pd.Timestamp("2026-09-01T00:00:00Z")
    worker = Worker(tmp_path)
    grid = pd.MultiIndex.from_product(
        [
            protocol()["regions"],
            pd.date_range(issue - pd.Timedelta(hours=169), issue - pd.Timedelta(hours=2), freq="h"),
        ],
        names=["region_code", "target_ts_utc"],
    ).to_frame(index=False)
    grid["target_load_mw"] = 100.0
    grid["source_cadence_minutes"] = 15
    grid["target_quality_status"] = "complete"
    if missing_region:
        grid = grid.loc[
            ~(
                grid.region_code.eq(missing_region)
                & grid.target_ts_utc.eq(issue - pd.Timedelta(hours=169))
            )
        ]
    worker.store.ingest(
        grid,
        retrieved_at=issue - pd.Timedelta(minutes=10),
        source_id="snapshot",
        source_kind="provisional",
    )
    directory = tmp_path / "calendar/20260831"
    directory.mkdir(parents=True)
    build_calendar_day(
        start_local=pd.Timestamp("2026-08-01").date(),
        end_local_exclusive=pd.Timestamp("2026-10-01").date(),
        public_holidays={},
        school_intervals=[],
    ).to_parquet(directory / "calendar_day.parquet", index=False)
    write_json_atomic(
        {"generated_at": "2026-08-01T00:00:00Z"}, directory / "calendar_data_quality.json"
    )
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    joblib.dump(
        {
            "specification": {"family": "weekly_naive"},
            "models": {},
            "fit_cutoff": "2026-08-01T00:00:00Z",
            "audits": [],
        },
        package_dir / "models.joblib",
    )
    seed = pd.DataFrame(
        {
            "region_code": pd.Series(dtype=str),
            "origin_ts_utc": pd.to_datetime([], utc=True),
            "target_ts_utc": pd.to_datetime([], utc=True),
            "horizon_hours": pd.Series(dtype=int),
            "target_load_mw": pd.Series(dtype=float),
            "prediction_mw": pd.Series(dtype=float),
            "eligible": pd.Series(dtype=bool),
        }
    )
    seed.to_parquet(package_dir / "calibration.parquet", index=False)
    manifest = {
        "release_id": "test",
        "created_at": "2026-08-01T00:00:00Z",
        "fit_cutoff": "2026-08-01T00:00:00Z",
        "regions": protocol()["regions"],
        "status": "experimental_shadow",
    }
    monkeypatch.setattr(module, "active_release", lambda root: (package_dir, manifest))
    monkeypatch.setattr(module, "stamp", lambda: (issue + pd.Timedelta(seconds=10)).isoformat())
    result = worker.issue(issue, now=issue + pd.Timedelta(seconds=10))
    assert len(result) == (11 if missing_region else 12)
    assert all(len(r["predictions"]) == 24 for r in result)
    assert all(p["prediction_mw"] == 100 for r in result for p in r["predictions"])
    assert all(p["lower_mw"] is None for r in result for p in r["predictions"])
    if missing_region:
        assert any(
            j["region"] == missing_region and j["status"] == "failed"
            for j in worker.store.health()["recent_jobs"]
        )
