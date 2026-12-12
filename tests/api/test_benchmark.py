"""Retrospective benchmark API: validation, fallbacks and metric definitions."""

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient

from powercast.api.benchmark import benchmark_router

SAMPLE = Path("data/sample/retrospective_forecasts.parquet")
RECORD = Path("docs/chronos2_evidence.json")


def client(tmp_path, sources):
    app = FastAPI()
    app.include_router(benchmark_router(sources, RECORD, tmp_path / "runtime"))
    return TestClient(app)


def test_summary_falls_back_to_committed_record_and_sample(tmp_path):
    api = client(tmp_path, [tmp_path / "full/predictions.parquet", SAMPLE])
    body = api.get("/benchmark/summary").json()
    assert body["summary_source"] == "committed evidence record"
    assert body["summary"]["models"]["lightgbm"]["equal_region_wape_percent"] > 0
    assert body["forecasts_are_sample"] and body["horizons_available"] == [1, 24]
    assert body["monthly_aggregate_wape_percent"] is None  # Needs all 24 horizons.
    assert body["protected_2024"] is None  # No local release package.
    missing = client(tmp_path, [tmp_path / "absent.parquet"])
    assert missing.get("/benchmark/summary").json()["forecasts_available"] is False
    assert (
        missing.get(
            "/benchmark/series",
            params={"region_code": "11", "start": "2026-10-01T00:00Z", "end": "2026-10-02T00:00Z"},
        ).status_code
        == 404
    )


def test_series_scores_match_direct_wape(tmp_path):
    api = client(tmp_path, [SAMPLE])
    params = {
        "region_code": "53",
        "start": "2026-10-01T00:00:00+02:00",
        "end": "2026-10-08T00:00:00+02:00",
        "horizon_hours": 24,
    }
    body = api.get("/benchmark/series", params=params).json()
    rows = pd.DataFrame(body["rows"])
    assert len(rows) == 7 * 24 and set(rows.horizon_hours) == {24}
    frame = pd.read_parquet(SAMPLE)
    frame = frame.loc[
        frame.input_eligible
        & frame.eligible
        & frame.region_code.eq("53")
        & frame.horizon_hours.eq(24)
        & frame.target_ts_utc.ge(pd.Timestamp(params["start"]))
        & frame.target_ts_utc.lt(pd.Timestamp(params["end"]))
    ]
    for model in ["lightgbm", "chronos2", "weekly_naive"]:
        error = frame[model] - frame.target_load_mw
        expected = 100 * error.abs().sum() / frame.target_load_mw.abs().sum()
        assert np.isclose(body["scores"][model]["wape_percent"], expected)
        assert np.isclose(body["scores"][model]["bias_mw"], error.mean())
    inside = frame.target_load_mw.between(frame.lightgbm_lower, frame.lightgbm_upper).mean()
    assert np.isclose(body["scores"]["lightgbm"]["interval"]["coverage"], inside)


def test_series_rejects_bad_requests(tmp_path):
    api = client(tmp_path, [SAMPLE])
    good = {"region_code": "11", "start": "2026-10-01T00:00Z", "end": "2026-10-02T00:00Z"}
    assert api.get("/benchmark/series", params=good).status_code == 200
    for change in [
        {"region_code": "94"},
        {"start": "2026-10-01T00:00"},
        {"start": "2026-10-03T00:00Z"},
        {"end": "2027-03-01T00:00Z"},
        {"start": "yesterday"},
    ]:
        assert api.get("/benchmark/series", params={**good, **change}).status_code == 422
    assert api.get("/benchmark/series", params={**good, "horizon_hours": 6}).status_code == 404
