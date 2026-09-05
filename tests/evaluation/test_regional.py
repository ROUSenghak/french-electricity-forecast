import numpy as np
import pandas as pd
import pytest

from powercast.evaluation.regional import (
    aggregate_metrics,
    fit_origin_for_fold,
    fitting_mask,
    metric_components,
)
from powercast.features.regional import ALL_OPERATIONAL_FEATURES, build_horizon_frame


def fold():
    return {
        "train_start_utc_inclusive": "2017-01-01T00:00:00Z",
        "train_end_utc_exclusive": "2021-01-01T00:00:00Z",
        "validation_start_utc_inclusive": "2021-01-01T00:00:00Z",
        "validation_end_utc_exclusive": "2022-01-01T00:00:00Z",
    }


def test_fitting_embargo_covers_earliest_origin_and_load_publication():
    cutoff = fit_origin_for_fold(fold())
    assert cutoff == pd.Timestamp("2020-12-31T00:00:00Z")
    frame = pd.DataFrame(
        {
            "target_ts_utc": pd.date_range(cutoff - pd.Timedelta(hours=2), periods=4, freq="h"),
            "target_load_mw": [10, 20, 30, 40],
        }
    )
    assert fitting_mask(frame, fold()).tolist() == [True, True, False, False]


def test_protected_2024_fold_is_rejected():
    unsafe = {**fold(), "validation_end_utc_exclusive": "2025-01-01T00:00:00Z"}
    with pytest.raises(ValueError, match="protected 2024"):
        fit_origin_for_fold(unsafe)


def test_missing_forecasts_keep_fixed_comparison_denominator():
    frame = pd.DataFrame(
        {
            "model": ["test"] * 3,
            "target_load_mw": [10, 20, 30],
            "annual_mean_population": [1000] * 3,
        }
    )
    components = metric_components(frame, [12, np.nan, 27], ["model"], np.array([True] * 3))
    metrics = aggregate_metrics(components, ["model"]).iloc[0]
    assert metrics["observations"] == 2
    assert metrics["expected"] == 3
    assert metrics["forecast_coverage"] == pytest.approx(2 / 3)
    assert not metrics["comparison_complete"]
    assert metrics["mae_mw"] == 2.5
    assert metrics["wape_percent"] == 12.5


def regional_frame():
    times = pd.date_range("2021-10-01", "2021-11-03", freq="h", tz="UTC")
    local = times.tz_convert("Europe/Paris")
    values = np.arange(len(times), dtype=float) + 100
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "region_name": "Test",
            "target_ts_utc": times,
            "target_local_hour": local.hour,
            "target_year_utc": times.year,
            "target_load_mw": values,
            "temperature_c": values / 10,
            "annual_mean_population": 1000,
            "target_hour_sin": np.sin(2 * np.pi * local.hour / 24),
            "target_hour_cos": np.cos(2 * np.pi * local.hour / 24),
            "target_day_of_year_sin": np.sin(2 * np.pi * local.dayofyear / 365.2425),
            "target_day_of_year_cos": np.cos(2 * np.pi * local.dayofyear / 365.2425),
            "target_is_weekend": local.dayofweek >= 5,
            "target_is_public_holiday": False,
            "target_is_school_holiday": False,
            "target_is_dst": [bool(t.dst()) for t in local],
        }
    )
    return summaries(frame)


def summaries(frame):
    for window in [24, 168]:
        frame[f"load_roll_{window}h_mean_at_t"] = frame["target_load_mw"].rolling(window).mean()
    for operation in ["mean", "min", "max"]:
        frame[f"temperature_roll_24h_{operation}_at_t"] = getattr(
            frame["temperature_c"].rolling(24), operation
        )()
    return frame


@pytest.mark.parametrize("horizon", [1, 24])
def test_regional_predictors_do_not_change_with_unavailable_load_or_weather(horizon):
    frame = regional_frame()
    origin = pd.Timestamp("2021-10-31T00:00:00Z")
    original = build_horizon_frame(frame, horizon)
    mutated = frame.copy()
    mutated.loc[mutated.target_ts_utc >= origin, "target_load_mw"] = 1e9
    mutated.loc[mutated.target_ts_utc > origin - pd.Timedelta(hours=48), "temperature_c"] = 1e9
    changed = build_horizon_frame(summaries(mutated), horizon)
    row = original["origin_ts_utc"].eq(origin)
    pd.testing.assert_frame_equal(
        original.loc[row, ALL_OPERATIONAL_FEATURES], changed.loc[row, ALL_OPERATIONAL_FEATURES]
    )


def test_regional_dst_targets_and_missing_history_remain_explicit():
    frame = regional_frame()
    missing_hour = pd.Timestamp("2021-10-31T01:00:00Z")
    frame.loc[frame.target_ts_utc.eq(missing_hour), "target_load_mw"] = np.nan
    built = build_horizon_frame(summaries(frame), 1)
    local = built.target_ts_utc.dt.tz_convert("Europe/Paris")
    folded = built.loc[(local.dt.date == missing_hour.date()) & (local.dt.hour == 2)]
    assert len(folded) == 2 and folded.target_ts_utc.nunique() == 2
    assert folded.target_load_mw.isna().sum() == 1
    subsequent = built.loc[built.origin_ts_utc.eq(missing_hour + pd.Timedelta(hours=1))].iloc[0]
    assert pd.isna(subsequent.load_latest_available_mw)
    assert pd.isna(subsequent.load_roll_24h_mean_mw)
