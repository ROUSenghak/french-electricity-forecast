"""Experiment snapshot validation and API contracts (the archive UI was retired)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi import FastAPI
from fastapi.testclient import TestClient

from powercast.api.experiments import experiment_router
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
