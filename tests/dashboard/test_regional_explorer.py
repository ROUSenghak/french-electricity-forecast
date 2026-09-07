"""Independent numerical, missing-data, API and linked-selection contracts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("streamlit")
import httpx
import streamlit as st
from fastapi import FastAPI
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from powercast.api.experiments import experiment_router
from powercast.dashboard.experiments import apply_selection
from powercast.dashboard.regional_charts import (
    MISSING,
    color_limits,
    comparison_scores,
    error_heatmap,
    region_map,
    regional_series,
)
from powercast.data.manifest import sha256_file
from powercast.serving.experiment_data import (
    COLUMNS,
    MODELS,
    REGIONS,
    ExperimentStore,
    prepare,
    validate_rows,
)


@pytest.fixture
def snapshot(tmp_path):
    origins = pd.date_range("2023-01-10", periods=2, freq="h", tz="UTC")
    rows = []
    for origin in origins:
        targets = pd.date_range(origin, periods=25, freq="h")[1:]
        for code in REGIONS:
            for h in range(1, 25):
                actual = 1000 + h * 10
                rows.append(
                    {
                        "region_code": code,
                        "origin_ts_utc": origin,
                        "target_ts_utc": targets[h - 1],
                        "horizon_hours": h,
                        "target_load_mw": actual,
                        "common_eligible": not (code == "11" and h in [5, 6]),
                        **{m: float(actual + (i + 1) * (h - 12)) for i, m in enumerate(MODELS)},
                    }
                )
    frame = pd.DataFrame(rows)
    frame.loc[frame.region_code.eq("11") & frame.horizon_hours.eq(5), "target_load_mw"] = np.nan
    frame.to_parquet(tmp_path / "2023-01-10.parquet", index=False)
    geometry = {
        "regions": [
            {
                "code": code,
                "name": name,
                "center": [500, 6500],
                "polygons": [[[480, 6480], [520, 6480], [520, 6520], [480, 6480]]],
            }
            for code, name in {**REGIONS, "94": "Corse"}.items()
        ]
    }
    (tmp_path / "map.json").write_text(json.dumps(geometry))
    manifest = {
        "format_version": 1,
        "models": MODELS,
        "regions": REGIONS,
        "origins": [o.isoformat() for o in origins],
        "days": {"2023-01-10": sha256_file(tmp_path / "2023-01-10.parquet")},
        "map_sha256": sha256_file(tmp_path / "map.json"),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return tmp_path, frame


def test_snapshot_mask_grid_and_timestamp_equivalence(snapshot):
    path, _ = snapshot
    store = ExperimentStore(path)
    response = store.forecast("2023-01-10T01:00:00+01:00")
    assert response == store.forecast("2023-01-10T00:00:00Z")
    rows = pd.DataFrame(response["rows"])
    assert len(rows) == 288
    assert rows.groupby("region_code").size().eq(24).all()
    excluded = rows.loc[~rows.common_eligible]
    assert excluded[list(MODELS)].isna().all().all()
    assert excluded.target_load_mw.notna().sum() == 1
    assert store.forecast("2023-01-10T01:00:00Z") != response
    json.dumps(response, allow_nan=False)


@pytest.mark.parametrize(
    "defect", ["duplicate", "region", "horizon", "time", "inf", "eligible", "grid"]
)
def test_validation_rejects_invalid_evidence(snapshot, defect):
    _, frame = snapshot
    if defect == "duplicate":
        frame = pd.concat([frame, frame.iloc[:1]])
    elif defect == "region":
        frame.loc[0, "region_code"] = "94"
    elif defect == "horizon":
        frame.loc[0, "horizon_hours"] = 0
    elif defect == "time":
        frame.loc[0, "target_ts_utc"] = pd.Timestamp("2024-01-01", tz="UTC")
    elif defect == "inf":
        frame.loc[0, "weekly_naive"] = np.inf
    elif defect == "eligible":
        frame.loc[0, "weekly_naive"] = np.nan
    else:
        frame = frame.iloc[1:]
    with pytest.raises(ValueError):
        validate_rows(frame)


def test_metrics_use_identical_eligible_observations(snapshot):
    path, _ = snapshot
    rows = pd.DataFrame(ExperimentStore(path).forecast("2023-01-10T00:00:00Z")["rows"])
    table = comparison_scores(rows, "11")
    hours = np.array([h for h in range(1, 25) if h not in [5, 6]])
    for i, label in enumerate(MODELS.values()):
        result = table.loc[table.Model.eq(label)].iloc[0]
        errors = (i + 1) * (hours - 12)
        assert result["Matched hours"] == 22
        assert result["MAE (MW)"] == pytest.approx(np.abs(errors).mean())
        assert result["RMSE (MW)"] == pytest.approx(np.sqrt((errors**2).mean()))
        assert result["Bias (MW)"] == pytest.approx(errors.mean())
        assert result["WAPE (%)"] == pytest.approx(
            100 * abs(errors).sum() / (1000 + hours * 10).sum()
        )
    rows["common_eligible"] = False
    empty = comparison_scores(rows, "11")
    assert empty["Matched hours"].eq(0).all()
    assert empty["MAE (MW)"].isna().all()
    assert empty["WAPE (%)"].isna().all()


def test_charts_keep_missing_values_signed_errors_and_fixed_scales(snapshot):
    path, _ = snapshot
    store = ExperimentStore(path)
    frame = pd.DataFrame(store.forecast("2023-01-10T00:00:00Z")["rows"])
    model = next(iter(MODELS))
    low, high = color_limits(frame, model, "Forecast error")
    assert low == -high
    first = region_map(frame, store.map, model, 1, "11", "Forecast error")
    last = region_map(frame, store.map, model, 24, "11", "Forecast error")
    assert first.data[-1].marker.cmin == last.data[-1].marker.cmin == low
    assert first.data[-1].marker.cmax == last.data[-1].marker.cmax == high
    assert first.data[12].fillcolor == MISSING  # Corse
    unavailable = region_map(frame, store.map, model, 5, "11", "Forecast error")
    assert unavailable.data[0].fillcolor == MISSING
    heat = error_heatmap(frame, model, "11", 1)
    assert heat.data[0].z[0, 0] == -11
    assert heat.data[0].z[0, 23] == 12
    assert np.isnan(heat.data[0].z[0, 4])
    series = regional_series(frame, "11", model, 24, [model, "weekly_naive"])
    assert len(series.data) == 3
    assert np.isnan(series.data[1].y[4])
    assert not series.data[1].connectgaps
    assert series.layout.shapes[0].x0 == "2023-01-11T00:00:00.000Z"


def test_linked_selection_accepts_only_region_and_horizon_points():
    state = {"experiment_region": "11", "experiment_horizon": 1}
    apply_selection(state, {"selection": {"points": [{"customdata": ["53", "Bretagne"]}]}})
    assert state == {"experiment_region": "53", "experiment_horizon": 1}
    apply_selection(state, {"selection": {"points": [{"customdata": ["84", 24]}]}}, heatmap=True)
    assert state == {"experiment_region": "84", "experiment_horizon": 24}
    for event in [
        {},
        {"selection": {"points": []}},
        {"selection": {"points": [{"customdata": ["94", 30]}]}},
    ]:
        apply_selection(state, event, heatmap=True)
        assert state == {"experiment_region": "84", "experiment_horizon": 24}


def test_experiment_api_validates_requests_and_corruption(snapshot):
    path, _ = snapshot
    app = FastAPI()
    app.include_router(experiment_router(path))
    with TestClient(app) as client:
        assert client.get("/experiments/catalog").status_code == 200
        assert (
            len(
                client.get(
                    "/experiments/forecast", params={"origin": "2023-01-10T00:00:00Z"}
                ).json()["rows"]
            )
            == 288
        )
        for bad in [
            "not-a-date",
            "2023-01-10",
            "2023-01-10T00:30:00Z",
            "2024-01-01T00:00:00Z",
            "2023-01-09T00:00:00Z",
        ]:
            assert client.get("/experiments/forecast", params={"origin": bad}).status_code == 422
    # Fresh reader must reject a changed partition, not serve apparently plausible numbers.
    (path / "2023-01-10.parquet").write_bytes(b"corrupt")
    app = FastAPI()
    app.include_router(experiment_router(path))
    with TestClient(app) as client:
        assert (
            client.get(
                "/experiments/forecast", params={"origin": "2023-01-10T00:00:00Z"}
            ).status_code
            == 503
        )
    (path / "map.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        ExperimentStore(path)


def test_optional_snapshot_unavailable_does_not_prevent_app_start(tmp_path):
    app = FastAPI()
    app.include_router(experiment_router(tmp_path / "absent"))
    with TestClient(app) as client:
        assert client.get("/experiments/catalog").status_code == 503
    with pytest.raises(FileExistsError):
        prepare(tmp_path, tmp_path, tmp_path)


@pytest.mark.parametrize("missing_all", [False, True])
def test_regional_workspace_reruns_and_download_scope(snapshot, monkeypatch, missing_all):
    st.cache_data.clear()  # Each case represents a different API deployment.
    path, frame = snapshot
    if missing_all:
        frame["common_eligible"] = False
        frame.to_parquet(path / "2023-01-10.parquet", index=False)
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["days"]["2023-01-10"] = sha256_file(path / "2023-01-10.parquet")
        (path / "manifest.json").write_text(json.dumps(manifest))
    app = FastAPI()
    app.include_router(experiment_router(path))
    with TestClient(app) as client:

        def transport(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", transport)
        script = """
from powercast.dashboard.app import api
from powercast.dashboard.experiments import render_experiments
render_experiments(api)
"""
        dashboard = AppTest.from_string(script, default_timeout=30).run()
        assert not dashboard.exception
        assert len(dashboard.get("plotly_chart")) == 3
        assert dashboard.metric[3].value == ("0 / 24" if missing_all else "22 / 24")
        if missing_all:
            assert dashboard.metric[0].value == "Unavailable"
            assert "No comparable forecasts" in dashboard.info[0].value
        dashboard.selectbox(key="experiment_region").set_value("53").run()
        dashboard.slider[0].set_value(24).run()
        dashboard.selectbox(key="experiment_model").set_value("weekly_naive").run()
        assert not dashboard.exception
        assert "Bretagne" in dashboard.subheader[0].value
        assert dashboard.metric[3].value == ("0 / 24" if missing_all else "24 / 24")
        exported = dashboard.dataframe[1].value
        assert set(exported.region_code) == {"53"}
        assert set(exported.selected_model) == {"weekly_naive"}
        assert exported.prediction_mw.equals(exported.weekly_naive)
        dashboard.selectbox(key="experiment_origin").set_value("2023-01-10T01:00:00+00:00").run()
        assert not dashboard.exception
        assert "01:00 UTC" in dashboard.subheader[0].value


def test_prepared_real_snapshot_reconciles_with_original_partitions():
    snapshot = Path("artifacts/control_tower/experiments")
    benchmark = Path("reports/regional_classical_benchmark/full/predictions")
    if not (snapshot / "manifest.json").exists() or not benchmark.exists():
        pytest.skip("Prepare the real benchmark snapshot for source reconciliation")
    store = ExperimentStore(snapshot)
    origins = ["2023-01-10T00:00:00Z", "2023-03-26T00:00:00Z", "2023-10-29T00:00:00Z"]
    prepared = pd.concat([pd.DataFrame(store.forecast(o)["rows"]) for o in origins])
    keys = ["origin_ts_utc", "region_code", "horizon_hours"]
    for h in range(1, 25):
        original = pd.read_parquet(
            benchmark / f"validation_2023_h{h:02}.parquet",
            columns=COLUMNS,
            filters=[("origin_ts_utc", "in", [pd.Timestamp(o) for o in origins])],
        )
        original.loc[~original.common_eligible, list(MODELS)] = np.nan
        candidate = prepared.loc[prepared.horizon_hours.eq(h)].copy()
        for column in ["origin_ts_utc", "target_ts_utc"]:
            candidate[column] = pd.to_datetime(candidate[column], utc=True)
        pd.testing.assert_frame_equal(
            original.set_index(keys).sort_index(),
            candidate.set_index(keys).sort_index(),
            check_exact=False,
            rtol=1e-12,
            atol=1e-9,
        )
