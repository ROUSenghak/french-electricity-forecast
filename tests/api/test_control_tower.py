"""API contracts, immutable replay, real pipeline inference and unavailable-service behavior."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from powercast.api.app import ForecastRequest, ReplayService, Settings, create_app, scores
from powercast.data.manifest import sha256_file
from powercast.features.regional import CALENDAR_FEATURES, NO_WEATHER_FEATURES, ridge_pipeline
from powercast.serving.regional_ridge import save_bundle
from powercast.serving.replay_data import available_origins, validate_frame


@pytest.fixture
def settings(tmp_path):
    bundle, replay = tmp_path / "bundle", tmp_path / "replay"
    times = pd.date_range("2022-12-24", "2023-01-20", freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "target_ts_utc": times,
            "target_load_mw": 1000 + 100 * np.sin(np.arange(len(times)) / 24),
        }
    )
    for name in CALENDAR_FEATURES:
        frame[name] = 0.0
    rng = np.random.default_rng(7)
    features = pd.DataFrame(
        rng.normal(size=(40, len(NO_WEATHER_FEATURES))), columns=NO_WEATHER_FEATURES
    )
    features["region_code"] = "11"
    models = {
        h: ridge_pipeline(NO_WEATHER_FEATURES, 100).fit(features, np.arange(40) + 1000)
        for h in range(1, 25)
    }
    fold = {
        "name": "validation_2023",
        "validation_start_utc_inclusive": "2023-01-01T00:00:00Z",
        "validation_end_utc_exclusive": "2024-01-01T00:00:00Z",
    }
    audits = [
        {
            "horizon_hours": h,
            "region_code": "11",
            "fold": "validation_2023",
            "alpha": 100.0,
            "weather": False,
            "common_training": False,
            "fit_origin_ts_utc": "2022-12-31T00:00:00Z",
        }
        for h in models
    ]
    save_bundle(bundle, models, "11", fold, audits, {})
    replay.mkdir()
    frame.to_parquet(replay / "hourly.parquet", index=False)
    (replay / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "mode": "historical_development_replay",
                "bundle_id": sha256_file(bundle / "manifest.json"),
                "region_name": "Test region",
                "hourly_sha256": sha256_file(replay / "hourly.parquet"),
                "prepared_at_utc": "2026-09-05T00:00:00Z",
            }
        )
    )
    return Settings(bundle=bundle, replay=replay, run_db=tmp_path / "runs.sqlite3")


def test_optional_experiments_do_not_block_serving(settings, tmp_path):
    settings.experiments = tmp_path / "no-experiment-snapshot"
    with TestClient(create_app(settings)) as client:
        assert client.get("/experiments/catalog").status_code == 503
        assert client.get("/health/ready").status_code == 200
        assert client.get("/catalog").status_code == 200


def test_prediction_persistence_metrics_and_contract(settings):
    request = {"region_code": "11", "origin_ts_utc": "2023-01-10T00:00:00Z"}
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/ready").status_code == 200
        assert len(client.get("/catalog").json()["origins"]) > 24
        response = client.post("/forecasts", json=request)
        assert response.status_code == 200
        run = response.json()
        rows = pd.DataFrame(run["predictions"])
        assert rows.horizon_hours.tolist() == list(range(1, 25))
        assert pd.to_datetime(rows.target_ts_utc, utc=True).tolist() == list(
            pd.date_range("2023-01-10T01:00:00Z", periods=24, freq="h")
        )
        errors = rows.prediction_mw - rows.target_load_mw
        assert run["metrics"]["mae_mw"] == pytest.approx(errors.abs().mean())
        assert run["metrics"]["rmse_mw"] == pytest.approx(np.sqrt(np.square(errors).mean()))
        assert run["metrics"]["bias_mw"] == pytest.approx(errors.mean())
        assert run["metrics"]["wape_percent"] == pytest.approx(
            100 * errors.abs().sum() / rows.target_load_mw.abs().sum()
        )
        assert client.post("/forecasts", json=request).json() == run
        assert (
            client.post(
                "/forecasts", json={**request, "origin_ts_utc": "2023-01-10T01:00:00+01:00"}
            ).json()
            == run
        )
        assert client.get("/health/ready").json()["saved_runs"] == 1
        assert client.get("/runs/missing").status_code == 404
        assert client.get("/runs?limit=0").status_code == 422
        for origin in [
            "2023-01-10",
            "2023-01-10T00:30:00Z",
            "2024-01-01T00:00:00Z",
            "2022-12-01T00:00:00Z",
            "invalid",
        ]:
            assert (
                client.post("/forecasts", json={**request, "origin_ts_utc": origin}).status_code
                == 422
            )
        assert client.post("/forecasts", json={**request, "region_code": "24"}).status_code == 422
        assert (
            client.post("/forecasts", json={**request, "model_path": "untrusted"}).status_code
            == 422
        )
    with TestClient(create_app(settings)) as client:
        assert client.get(f"/runs/{run['run_id']}").json() == run
        assert len(client.get("/runs").json()) == 1
        assert client.get("/health/ready").json()["recent_attempts"][0]["status"] == "rejected"


def test_future_actuals_never_change_predictions(settings):
    service = ReplayService(settings)
    request = ForecastRequest(origin_ts_utc="2023-01-10T00:00:00Z")
    original = service.forecast(request)
    service.frame.loc[
        service.frame.target_ts_utc.ge(pd.Timestamp(request.origin_ts_utc)), "target_load_mw"
    ] = 999999
    # Force a new run identity, so a cached prediction cannot make this test pass.
    service.data_id = "changed-observation-snapshot"
    changed = service.forecast(request)
    assert original["run_id"] != changed["run_id"]
    assert original["input_id"] == changed["input_id"]
    np.testing.assert_array_equal(
        [p["prediction_mw"] for p in original["predictions"]],
        [p["prediction_mw"] for p in changed["predictions"]],
    )
    assert original["metrics"] != changed["metrics"]


def test_missing_history_and_grid(settings):
    service = ReplayService(settings)
    origin = pd.Timestamp("2023-01-10T00:00:00Z")
    frame = service.frame.copy()
    frame.loc[frame.target_ts_utc.eq(origin - pd.Timedelta(hours=1)), "target_load_mw"] = np.nan
    assert origin not in available_origins(frame, service.manifest)
    service.frame = frame
    with pytest.raises(ValueError, match="Missing or nonfinite"):
        service.forecast(ForecastRequest(origin_ts_utc=origin.isoformat()))
    with pytest.raises(ValueError, match="grid"):
        validate_frame(frame.iloc[1:].sample(frac=1), "11")
    assert scores([np.nan] * 24, [100] * 24)["mae_mw"] is None
    assert scores([0, 0], [1, 2])["wape_percent"] is None
    assert scores([10, np.nan], [12, 30])["observed_hours"] == 1


def test_unavailable_and_corrupt_snapshot(settings):
    with (settings.replay / "hourly.parquet").open("ab") as output:
        output.write(b"corrupt")
    with TestClient(create_app(settings)) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert client.get("/catalog").status_code == 503
        assert (
            client.post("/forecasts", json={"origin_ts_utc": "2023-01-10T00:00:00Z"}).status_code
            == 503
        )


def test_inference_failure_is_visible(settings, monkeypatch):
    def fail(*args):
        raise RuntimeError("Deliberate inference failure")

    monkeypatch.setattr("powercast.api.app.predict_models", fail)
    with TestClient(create_app(settings)) as client:
        response = client.post("/forecasts", json={"origin_ts_utc": "2023-01-10T00:00:00Z"})
        assert response.status_code == 503
        health = client.get("/health/ready").json()
        assert health["saved_runs"] == 0
        assert health["recent_attempts"][0]["status"] == "failed"


def block_audits(store, status=None):
    """Fail a real SQLite insert, including inserts inside a larger transaction."""
    condition = "" if status is None else f"WHEN NEW.status = '{status}'"
    with store.connect() as db:
        db.execute(
            f"CREATE TRIGGER reject_audit BEFORE INSERT ON attempts {condition} "
            "BEGIN SELECT RAISE(ABORT, 'injected audit failure'); END"
        )


def test_success_audit_failure_rolls_back_and_retry_recovers(settings):
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        store = client.app.state.service.store
        block_audits(store, "success")
        request = {"origin_ts_utc": "2023-01-10T00:00:00Z"}
        response = client.post("/forecasts", json=request)
        assert response.status_code == 503
        with store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
            assert (
                db.execute("SELECT COUNT(*) FROM attempts WHERE status='success'").fetchone()[0]
                == 0
            )
        assert client.get("/health/ready").status_code == 503
        with store.connect() as db:
            db.execute("DROP TRIGGER reject_audit")
        result = client.post("/forecasts", json=request)
        assert result.status_code == 200
        assert client.post("/forecasts", json=request).json() == result.json()
        health = client.get("/health/ready").json()
        assert health["saved_runs"] == 1
        assert sum(a["status"] == "success" for a in health["recent_attempts"]) == 2


@pytest.mark.parametrize("invalid_request", [True, False])
def test_failed_audit_cannot_mask_validation_or_inference_error(
    settings, monkeypatch, caplog, invalid_request
):
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        block_audits(client.app.state.service.store)

        def fail(*args):
            raise RuntimeError("injected model failure")

        monkeypatch.setattr("powercast.api.app.predict_models", fail)
        origin = "invalid" if invalid_request else "2023-01-10T00:00:00Z"
        response = client.post("/forecasts", json={"origin_ts_utc": origin})
        assert response.status_code == (422 if invalid_request else 503)
        assert "Could not record" in caplog.text
        assert client.get("/runs").json() == []


def test_cached_run_survives_failed_retry_audit(settings):
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        request = {"origin_ts_utc": "2023-01-10T00:00:00Z"}
        original = client.post("/forecasts", json=request).json()
        store = client.app.state.service.store
        block_audits(store, "success")
        assert client.post("/forecasts", json=request).status_code == 503
        assert client.get(f"/runs/{original['run_id']}").json() == original
        with store.connect() as db:
            db.execute("DROP TRIGGER reject_audit")
        assert client.post("/forecasts", json=request).json() == original


def test_readonly_storage_is_not_ready_and_reads_still_work(settings, monkeypatch):
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        store = client.app.state.service.store

        @contextmanager
        def readonly(**kwargs):
            db = sqlite3.connect(f"{settings.run_db.as_uri()}?mode=ro", uri=True)
            try:
                with db:
                    yield db
            finally:
                db.close()

        with monkeypatch.context() as patch:
            patch.setattr(store, "connect", readonly)
            assert client.get("/health/live").status_code == 200
            assert client.get("/runs").status_code == 200
            assert client.get("/health/ready").status_code == 503
            assert (
                client.post(
                    "/forecasts", json={"origin_ts_utc": "2023-01-10T00:00:00Z"}
                ).status_code
                == 503
            )
        health = client.get("/health/ready").json()
        assert health["saved_runs"] == 0
        assert health["recent_attempts"] == []


def test_readiness_probes_leave_no_records_and_detect_write_lock(settings):
    with TestClient(create_app(settings)) as client:
        for _ in range(3):
            assert client.get("/health/ready").json()["recent_attempts"] == []
        with sqlite3.connect(settings.run_db) as writer:
            writer.execute("BEGIN IMMEDIATE")
            assert client.get("/health/ready").status_code == 503
            assert client.get("/health/live").status_code == 200
            writer.rollback()
        assert client.get("/health/ready").status_code == 200
        store = client.app.state.service.store
        with store.connect() as db:
            assert db.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0


def test_commit_failure_rolls_back_both_writes(settings, monkeypatch):
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        store = client.app.state.service.store
        original_connect = store.connect
        pending_counts = []

        @contextmanager
        def fail_commit(**kwargs):
            with original_connect(**kwargs) as db:
                yield db
                if db.in_transaction:
                    pending_counts.append(
                        (
                            db.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
                            db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0],
                        )
                    )
                    raise sqlite3.OperationalError("injected commit failure")

        with monkeypatch.context() as patch:
            patch.setattr(store, "connect", fail_commit)
            assert (
                client.post(
                    "/forecasts", json={"origin_ts_utc": "2023-01-10T00:00:00Z"}
                ).status_code
                == 503
            )
        health = client.get("/health/ready").json()
        assert health["saved_runs"] == 0
        assert health["recent_attempts"] == []
        assert (1, 1) in pending_counts


def test_simultaneous_duplicate_requests_preserve_one_run(settings):
    with TestClient(create_app(settings)) as client:

        def request(_):
            result = client.post("/forecasts", json={"origin_ts_utc": "2023-01-10T00:00:00Z"})
            assert result.status_code == 200
            return result.json()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(request, range(4)))
        assert all(result == results[0] for result in results)
        health = client.get("/health/ready").json()
        assert health["saved_runs"] == 1
        assert len(health["recent_attempts"]) == 4
        assert all(attempt["status"] == "success" for attempt in health["recent_attempts"])


def test_storage_read_errors_return_structured_503(settings):
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        with client.app.state.service.store.connect() as db:
            db.execute("DROP TABLE runs")
        for path in ["/health/ready", "/runs", "/runs/unknown"]:
            response = client.get(path)
            assert response.status_code == 503
            assert response.json() == {"detail": "Run storage unavailable"}


def test_corrupt_run_database_leaves_liveness_available(settings):
    settings.run_db.write_bytes(b"invalid SQLite database")
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        assert client.get("/runs").status_code == 503
