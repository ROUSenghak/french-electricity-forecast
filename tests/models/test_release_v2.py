"""Scientific release contracts independently checked before expensive experiments."""

import json

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from powercast.features.regional import CALENDAR_FEATURES
from powercast.v2.data import aggregate_raw, load_final_hourly
from powercast.v2.estimators import fit_classical, fit_tabular, predict_classical, predict_tabular
from powercast.v2.features import FEATURES, build_features, origin_features
from powercast.v2.metrics import (
    add_intervals,
    interval_scores,
    paired_bootstrap,
    point_scores,
    primary_score,
)
from powercast.v2.protocol import require_freeze, seal_protocol
from powercast.v2.study import cutoff_for_year, training_rows


@pytest.fixture
def hourly():
    ts = pd.date_range("2020-12-01", "2021-01-10", freq="h", tz="UTC")
    frames = []
    for code in ["11", "53"]:
        frame = pd.DataFrame(
            {
                "region_code": code,
                "target_ts_utc": ts,
                "target_load_mw": 1000.0 + np.arange(len(ts)),
            }
        )
        for column in CALENDAR_FEATURES:
            frame[column] = 0.0
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_two_hour_information_contract(hourly):
    issue = pd.Timestamp("2021-01-03", tz="UTC")
    actual = origin_features(hourly, issue, ["11", "53"])
    series = hourly.loc[hourly.region_code.eq("11")].set_index("target_ts_utc").target_load_mw
    first = actual.iloc[0]
    assert first.load_latest_available_mw == series.loc[issue - pd.Timedelta(hours=2)]
    assert (
        first.load_roll_168h_mean_mw
        == series.loc[issue - pd.Timedelta(hours=169) : issue - pd.Timedelta(hours=2)].mean()
    )
    assert first.load_origin_lag_24h_mw == series.loc[issue - pd.Timedelta(hours=24)]
    assert first.load_target_lag_168h_mw == series.loc[issue - pd.Timedelta(hours=167)]
    changed = hourly.copy()
    changed.loc[changed.target_ts_utc.gt(issue - pd.Timedelta(hours=2)), "target_load_mw"] = 1e12
    pd.testing.assert_frame_equal(
        actual[FEATURES], origin_features(changed, issue, ["11", "53"])[FEATURES]
    )
    changed = hourly.copy()
    changed.loc[changed.target_ts_utc.eq(issue - pd.Timedelta(hours=169)), "target_load_mw"] = (
        np.nan
    )
    assert not origin_features(changed, issue, ["11", "53"]).input_eligible.any()


def test_training_embargo_and_protected_gate(hourly, tmp_path):
    features = build_features(hourly, 24)
    train = training_rows(features, 2021)
    assert (train.target_ts_utc + pd.Timedelta(hours=2)).max() <= cutoff_for_year(2021)
    assert train.target_ts_utc.max() < pd.Timestamp("2020-12-31", tz="UTC")
    seal_protocol(tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        require_freeze(tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        load_final_hourly(tmp_path)


@pytest.mark.parametrize("cadence", [15, 30])
def test_hourly_aggregation_requires_complete_expected_slots(cadence):
    ts = pd.date_range("2023-01-01", periods=60 // cadence, freq=f"{cadence}min", tz="UTC")
    raw = pd.DataFrame(
        {"code_insee_region": "11", "date_heure": ts, "consommation": np.arange(len(ts)) * 100.0}
    )
    args = dict(
        start="2023-01-01T00:00:00Z",
        end="2023-01-01T01:00:00Z",
        cadence_minutes=cadence,
        regions=["11"],
    )
    frame, _ = aggregate_raw(raw, **args)
    assert frame.target_load_mw.iloc[0] == raw.consommation.mean()
    assert aggregate_raw(raw.iloc[:-1], **args)[0].target_load_mw.isna().all()
    assert aggregate_raw(pd.concat([raw, raw.iloc[:1]]), **args)[0].target_load_mw.isna().all()
    assert (
        aggregate_raw(raw, retrieved_at="2023-01-01T00:45:00Z", **args)[0]
        .target_load_mw.isna()
        .all()
    )
    raw.loc[0, "consommation"] = np.nan
    assert aggregate_raw(raw, **args)[0].target_load_mw.isna().all()


def test_quarter_hour_gaps_cannot_masquerade_as_half_hour_source():
    raw = pd.DataFrame(
        {
            "code_insee_region": "11",
            "date_heure": ["2023-01-01T00:00:00Z", "2023-01-01T00:30:00Z"],
            "consommation": [0, 100],
        }
    )
    f, _ = aggregate_raw(
        raw,
        start="2023-01-01T00:00:00Z",
        end="2023-01-01T01:00:00Z",
        cadence_minutes=15,
        regions=["11"],
    )
    assert f.target_load_mw.isna().all()


def test_equal_region_scoring_and_failures_not_hidden():
    frame = pd.DataFrame(
        {
            "region_code": ["11", "11", "53", "53"],
            "year": 2023,
            "target_load_mw": [1000.0, 1000.0, 100.0, 100.0],
            "prediction_mw": [1100.0, 900.0, 120.0, 80.0],
            "eligible": True,
        }
    )
    assert primary_score(frame) == pytest.approx(15.0)  # mean(10%, 20%)
    assert point_scores(frame)["mae_mw"] == 60
    assert point_scores(frame)["bias_mw"] == 0
    frame.loc[0, "prediction_mw"] = np.nan
    assert point_scores(frame)["forecast_coverage"] == 0.75
    assert point_scores(frame)["wape_percent"] is None
    assert primary_score(frame) == float("inf")


def test_intervals_use_only_available_out_of_sample_errors():
    origins = pd.date_range("2023-01-01", periods=300, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "origin_ts_utc": origins,
            "target_ts_utc": origins + pd.Timedelta(hours=1),
            "horizon_hours": 1,
            "target_load_mw": 100.0,
            "prediction_mw": 110.0,
            "eligible": True,
        }
    )
    result = add_intervals(frame)
    assert result.loc[201, "calibration_count"] == 199
    assert np.isnan(result.loc[201, "lower_mw"])
    assert result.loc[202, "calibration_count"] == 200
    assert result.loc[202, "lower_mw"] == 100
    altered = frame.copy()
    altered.loc[altered.target_ts_utc + pd.Timedelta(hours=2) > origins[250], "target_load_mw"] = (
        1e9
    )
    np.testing.assert_allclose(
        add_intervals(altered).loc[:250, "lower_mw"], result.loc[:250, "lower_mw"], equal_nan=True
    )
    old = frame.iloc[:210].copy()
    future = frame.iloc[-1:].copy()
    future["origin_ts_utc"] += pd.Timedelta(days=100)
    future["target_ts_utc"] += pd.Timedelta(days=100)
    assert add_intervals(future, old).calibration_count.iloc[0] == 0
    assert interval_scores(result)["coverage"] == 1


def test_actual_retrieval_controls_interval_availability():
    now = pd.Timestamp("2023-02-01", tz="UTC")
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "origin_ts_utc": [now - pd.Timedelta(days=2), now],
            "target_ts_utc": [
                now - pd.Timedelta(days=2) + pd.Timedelta(hours=1),
                now + pd.Timedelta(hours=1),
            ],
            "horizon_hours": 1,
            "target_load_mw": 100.0,
            "prediction_mw": 110.0,
            "eligible": True,
            "actual_available_ts_utc": [now + pd.Timedelta(hours=1), now + pd.Timedelta(hours=3)],
        }
    )
    assert add_intervals(frame, minimum=1).lower_mw.isna().all()


@pytest.mark.parametrize(
    "spec",
    [
        {"order": [1, 0, 0], "seasonal_order": [0, 0, 0, 0], "trend": "c"},
        {"order": [1, 1, 0], "seasonal_order": [0, 0, 0, 0], "trend": "n"},
        {"order": [1, 0, 0], "seasonal_order": [1, 0, 0, 24], "trend": "c"},
    ],
)
def test_classical_forecasts_start_three_steps_after_o_minus_two(spec):
    rng = np.random.default_rng(42)
    series = pd.Series(
        100 + rng.normal(size=600),
        index=pd.date_range("2020-01-01", periods=600, freq="h", tz="UTC"),
    )
    issue = series.index[550]
    model = fit_classical(series, series.index[450], spec)
    prediction = predict_classical(model, series, [issue])[0]
    available = series.loc[: issue - pd.Timedelta(hours=2)]
    direct = SARIMAX((available - model["mean"]) / model["scale"], **model["options"]).filter(
        model["parameters"]
    )
    expected = (
        direct.get_forecast(26).predicted_mean.iloc[2:].to_numpy() * model["scale"] + model["mean"]
    )
    np.testing.assert_allclose(prediction, expected, rtol=1e-10)
    changed = series.copy()
    changed.loc[issue - pd.Timedelta(hours=1) :] = 1e8
    np.testing.assert_allclose(predict_classical(model, changed, [issue])[0], prediction)


@pytest.mark.parametrize("family", ["pooled_ridge", "regional_ridge", "lightgbm"])
def test_tabular_roundtrip_and_prediction_parity(hourly, tmp_path, family):
    import joblib

    spec = {"family": family, "alpha": 100, "parameters": {"n_estimators": 10, "num_leaves": 15}}
    frame = build_features(hourly, 1)
    train = training_rows(frame, 2021)
    model = fit_tabular(train, spec)
    valid = frame.loc[frame.year.eq(2021)]
    expected = predict_tabular(model, valid)
    joblib.dump(model, tmp_path / "model.joblib")
    np.testing.assert_array_equal(
        predict_tabular(joblib.load(tmp_path / "model.joblib"), valid), expected
    )


def test_paired_bootstrap_keeps_region_weights():
    origins = pd.date_range("2023-01-01", periods=24 * 28, freq="h", tz="UTC")
    frames = [
        pd.DataFrame(
            {
                "region_code": r,
                "year": 2023,
                "origin_ts_utc": origins,
                "target_load_mw": y,
                "candidate": y * 1.01,
                "reference": y * 1.1,
                "eligible": True,
            }
        )
        for r, y in [("11", 1000.0), ("53", 100.0)]
    ]
    evidence = paired_bootstrap(pd.concat(frames), "candidate", "reference", repetitions=20)
    assert evidence["lower_pp"] == pytest.approx(-9)
    assert evidence["upper_pp"] == pytest.approx(-9)
    json.dumps(evidence, allow_nan=False)
