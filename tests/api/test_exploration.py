"""Saved-evidence routing and live-vintage reconciliation without retraining."""

import json

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from powercast.api.exploration import exploration_router
from powercast.data.manifest import sha256_file
from powercast.v2.metrics import grouped_scores, point_scores
from powercast.v2.protocol import protocol
from powercast.v2.runtime import LiveStore, identity


@pytest.fixture
def final_evidence(tmp_path):
    base = tmp_path / "final_2024"
    rows = []
    for issue, horizons in [
        ("2023-12-31T23:00Z", [1, 2]),
        ("2024-01-10T00:00Z", range(1, 25)),
        ("2024-12-31T22:00Z", [1]),
    ]:
        for r in protocol()["regions"]:
            for h in horizons:
                rows.append(
                    dict(
                        region_code=r,
                        origin_ts_utc=pd.Timestamp(issue),
                        target_ts_utc=pd.Timestamp(issue) + pd.Timedelta(hours=h),
                        horizon_hours=h,
                        year=2024,
                        target_load_mw=100.0,
                        prediction_mw=110.0,
                        input_eligible=True,
                        eligible=True,
                        lower_mw=90.0,
                        upper_mw=130.0,
                        calibration_count=250,
                    )
                )
    frame = pd.DataFrame(rows)
    decision = {
        "selected": "lightgbm_trial_36",
        "freeze_sha256": "frozen",
        "evaluation_id": "amended",
        "primary_wape_percent": 10.0,
        "reference_wape_percent": 20.0,
        "status": "validated_shadow",
        "gates": {"complete_predictions": True},
        "paired_95_ci": {"lower_pp": -11.0, "upper_pp": -9.0},
    }
    for role, value in [("chosen", 110.0), ("reference", 120.0)]:
        path = base / role
        path.mkdir(parents=True)
        saved = frame.assign(prediction_mw=value)
        saved.to_parquet(path / "predictions.parquet", index=False)
        decision["predictions_sha256" if role == "chosen" else "reference_predictions_sha256"] = (
            sha256_file(path / "predictions.parquet")
        )
        grouped_scores(saved, ["horizon_hours"]).to_csv(path / "by_horizon_hours.csv", index=False)
        (path / "summary.json").write_text(json.dumps({"aggregate": point_scores(saved)}))
    (base / "decision.json").write_text(json.dumps(decision))
    return tmp_path


def client_for(root, evidence):
    app = FastAPI()
    app.include_router(exploration_router(root, evidence))
    return TestClient(app)


def test_final_catalogue_boundaries_and_explicit_reference(final_evidence, tmp_path):
    client = client_for(tmp_path / "runtime", final_evidence)
    catalog = client.get("/evidence/final/catalog").json()
    assert len(catalog["origins"]) == 3
    assert catalog["origins"][0]["complete_grid"] is False
    assert catalog["origins"][1]["complete_grid"] is True
    params = {"origin_ts_utc": "2024-01-10T00:00Z"}
    chosen = client.get("/evidence/final/curve", params=params).json()
    reference = client.get("/evidence/final/curve", params={**params, "role": "reference"}).json()
    assert len(chosen["rows"]) == 288
    assert {r["prediction_mw"] for r in chosen["rows"]} == {110.0}
    assert {r["prediction_mw"] for r in reference["rows"]} == {120.0}
    assert reference["role"] == "reference"
    assert not (tmp_path / "runtime").exists()  # Browsing evidence never initializes live storage.
    assert (
        client.get("/evidence/final/curve", params={**params, "role": "../chosen"}).status_code
        == 422
    )
    assert (
        client.get(
            "/evidence/final/curve", params={"origin_ts_utc": "2024-02-01T00:00Z"}
        ).status_code
        == 404
    )
    assert (
        client.get("/evidence/final/curve", params={"origin_ts_utc": "2024-01-10"}).status_code
        == 422
    )
    diag = client.get("/evidence/final/diagnostics", params={"role": "reference"}).json()
    assert diag["rows"][0]["wape_percent"] == 20


def test_corrupted_evidence_is_not_served_from_cache(final_evidence, tmp_path):
    client = client_for(tmp_path / "runtime", final_evidence)
    assert client.get("/evidence/final/catalog").status_code == 200
    path = final_evidence / "final_2024/chosen/predictions.parquet"
    path.write_bytes(b"bad")
    assert client.get("/evidence/final/catalog").status_code == 503


def live_fixture(root):
    store = LiveStore(root / "live.sqlite3")
    issue = pd.Timestamp("2026-09-01T00:00Z")
    payload = {
        "run_id": identity("one"),
        "region_code": "11",
        "origin_ts_utc": issue.isoformat(),
        "release_id": "test",
        "predictions": [
            {
                "region_code": "11",
                "target_ts_utc": (issue + pd.Timedelta(hours=h)).isoformat(),
                "horizon_hours": h,
                "prediction_mw": 100.0,
                "lower_mw": 90.0,
                "upper_mw": 110.0,
            }
            for h in range(1, 25)
        ],
    }
    store.save(payload)
    for value, when, source in [
        (110.0, "2026-09-01T03:10Z", "first"),
        (120.0, "2026-09-01T04:10Z", "revised"),
    ]:
        frame = pd.DataFrame(
            {
                "region_code": ["11"],
                "target_ts_utc": [issue + pd.Timedelta(hours=1)],
                "target_load_mw": [value],
                "target_quality_status": ["complete"],
                "source_cadence_minutes": [15],
                "source_status": ["provisional" if source == "first" else "consolidated"],
            }
        )
        store.ingest(frame, retrieved_at=when, source_id=source, source_kind=source)
        store.evaluate(pd.Timestamp(when) + pd.Timedelta(minutes=1))
    return store, payload


def test_live_history_vintages_maturity_and_no_mutation(tmp_path, monkeypatch):
    from powercast.api import exploration

    store, payload = live_fixture(tmp_path)
    monkeypatch.setattr(exploration, "stamp", lambda: "2026-09-01T04:30:00+00:00")
    client = client_for(tmp_path, tmp_path / "evidence")
    params = {"origin_ts_utc": payload["origin_ts_utc"]}
    latest = client.get("/live/history/curve", params=params).json()
    first = client.get("/live/history/curve", params={**params, "vintage": "first"}).json()
    assert latest["rows"][0]["target_load_mw"] == 120
    assert first["rows"][0]["target_load_mw"] == 110
    assert latest["rows"][0]["source_status"] == "consolidated"
    assert latest["rows"][3]["eligible"] is False
    assert len(latest["missing_regions"]) == 11
    empty = client.get("/live/history/curve", params={"origin_ts_utc": "2026-09-01T04:00Z"}).json()
    assert empty["rows"] == [] and len(empty["missing_regions"]) == 12
    result = client.get(
        "/live/performance",
        params={"start": params["origin_ts_utc"], "end": params["origin_ts_utc"]},
    ).json()
    assert result["point"]["mae_mw"] == 20
    assert result["mean_regional_wape_percent"] == pytest.approx(100 / 6)
    assert result["mature_instances"] == 2 and result["scored_instances"] == 1
    assert result["interval"]["coverage"] == 0
    assert store.get(payload["run_id"]) == payload
    assert (
        client.get(
            "/live/performance", params={"start": "2026-01-01T00:00Z", "end": "2026-09-01T00:00Z"}
        ).status_code
        == 422
    )
    assert client.get("/live/history/origins", params={"limit": 1000}).status_code == 422
    assert (
        client.get("/live/history/origins").json()["scheduled_origin"]
        == "2026-09-01T04:00:00+00:00"
    )
