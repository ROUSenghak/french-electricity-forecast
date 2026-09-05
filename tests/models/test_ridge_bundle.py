import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from powercast.features.regional import NO_WEATHER_FEATURES, build_horizon_frame
from powercast.models.regional_ridge import fit_horizon
from powercast.serving.regional_ridge import (
    load_bundle,
    origin_features,
    predict_bundle,
    predict_models,
    prepare_context,
    save_bundle,
)

ORIGIN = pd.Timestamp("2021-01-10T00:00:00Z")
FOLD = {
    "name": "validation_2021",
    "train_start_utc_inclusive": "2020-12-01T00:00:00Z",
    "train_end_utc_exclusive": "2021-01-01T00:00:00Z",
    "validation_start_utc_inclusive": "2021-01-01T00:00:00Z",
    "validation_end_utc_exclusive": "2022-01-01T00:00:00Z",
}


@pytest.fixture
def frame():
    times = pd.date_range("2020-12-01", "2021-01-20", inclusive="left", freq="h", tz="UTC")
    local = times.tz_convert("Europe/Paris")
    rng = np.random.default_rng(53)
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "region_name": "Test",
            "target_ts_utc": times,
            "target_local_hour": local.hour,
            "target_year_utc": times.year,
            "target_load_mw": 1000
            + 100 * np.sin(np.arange(len(times)) / 24)
            + rng.normal(size=len(times)),
            "annual_mean_population": 1000,
            "target_hour_sin": np.sin(2 * np.pi * local.hour / 24),
            "target_hour_cos": np.cos(2 * np.pi * local.hour / 24),
            "target_day_of_year_sin": np.sin(2 * np.pi * local.dayofyear / 365.2425),
            "target_day_of_year_cos": np.cos(2 * np.pi * local.dayofyear / 365.2425),
            "target_is_weekend": local.dayofweek >= 5,
            "target_is_public_holiday": False,
            "target_is_school_holiday": False,
            "target_is_dst": [bool(t.dst()) for t in local],
            "temperature_c": rng.normal(10, 2, len(times)),
        }
    )
    for window in (24, 168):
        frame[f"load_roll_{window}h_mean_at_t"] = frame.target_load_mw.rolling(window).mean()
    for operation in ("mean", "min", "max"):
        frame[f"temperature_roll_24h_{operation}_at_t"] = getattr(
            frame.temperature_c.rolling(24), operation
        )()
    return frame


def test_replay_features_match_research_and_ignore_future_labels(frame):
    expected = pd.concat(
        [
            (built := build_horizon_frame(frame, h)).loc[built.origin_ts_utc.eq(ORIGIN)]
            for h in range(1, 25)
        ],
        ignore_index=True,
    )
    actual = origin_features(frame, ORIGIN, "11")
    pd.testing.assert_frame_equal(actual[NO_WEATHER_FEATURES], expected[NO_WEATHER_FEATURES])
    changed = frame.copy()
    changed.loc[changed.target_ts_utc.ge(ORIGIN), "target_load_mw"] = 1e12
    changed["temperature_c"] = 1e12
    pd.testing.assert_frame_equal(actual, origin_features(changed, ORIGIN, "11"))
    context = prepare_context(frame, ORIGIN, "11")
    assert len(context) == 193
    assert context.loc[context.target_ts_utc.ge(ORIGIN), "target_load_mw"].isna().all()
    with pytest.raises(ValueError, match="complete unique UTC grid"):
        origin_features(context.iloc[1:], ORIGIN, "11")
    context.loc[context.target_ts_utc.eq(ORIGIN - pd.Timedelta(hours=1)), "target_load_mw"] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        origin_features(context, ORIGIN, "11")


def test_weather_ablation_uses_identical_training_support(frame):
    built = build_horizon_frame(frame, 1)
    built.loc[built.index[250:300], "temperature_latest_available_c"] = np.nan
    _, regular = fit_horizon(built, FOLD, "11")
    _, control = fit_horizon(built, FOLD, "11", common_training=True)
    _, weather = fit_horizon(built, FOLD, "11", weather=True, common_training=True)
    assert control["training_observed_hours"] == weather["training_observed_hours"]
    assert control["training_observed_hours"] < regular["training_observed_hours"]


def test_bundle_round_trip_in_fresh_process_and_rejects_invalid_requests(frame, tmp_path):
    models, audits = {}, []
    for h in range(1, 25):
        models[h], audit = fit_horizon(build_horizon_frame(frame, h), FOLD, "11")
        audits.append(audit)
    bundle = tmp_path / "bundle"
    context = prepare_context(frame, ORIGIN, "11")
    expected = predict_models(models, origin_features(context, ORIGIN, "11"))
    save_bundle(bundle, models, "11", FOLD, audits, {}, context)
    output = tmp_path / "predictions.csv"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "powercast.serving.regional_ridge",
            "--bundle",
            str(bundle),
            "--context",
            str(bundle / "example_context.parquet"),
            "--origin",
            str(ORIGIN),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = pd.read_csv(output)
    np.testing.assert_allclose(loaded.prediction_mw, expected.prediction_mw, rtol=1e-12)
    assert len(loaded) == 24 and loaded.model_id.nunique() == 1
    with pytest.raises(ValueError, match="predates"):
        predict_bundle(bundle, context, "2020-12-30T00:00:00Z")
    with pytest.raises(ValueError, match="timezone"):
        predict_bundle(bundle, context, "2021-01-10")
    with pytest.raises(ValueError, match="protected 2024"):
        predict_bundle(bundle, context, "2024-01-10T00:00:00Z")
    with pytest.raises(ValueError, match="complete unique UTC grid"):
        predict_bundle(bundle, context.assign(region_code="24"), ORIGIN)
    with pytest.raises(FileExistsError):
        save_bundle(bundle, models, "11", FOLD, audits, {})
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["mode"] == "historical_development_replay"
    with (bundle / "models.joblib").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="integrity"):
        load_bundle(bundle)
