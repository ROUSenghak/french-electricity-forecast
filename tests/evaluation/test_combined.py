"""Check fixed switching, audited state reuse, and complete generated comparisons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powercast.evaluation.combined import (
    HYBRID_IMPROVED,
    HYBRID_ORIGINAL,
    IMPROVED,
    LABELS,
    ORIGINAL,
    RIDGE,
    fixed_switch,
    forecast_from_audit,
)
from powercast.models.classical import fit_and_forecast


def test_fixed_switch_uses_horizon_only_and_preserves_missing_selected_model():
    frame = pd.DataFrame(
        {
            "horizon_hours": [1, 4, 5, 24],
            ORIGINAL: [10, np.nan, 30, 40],
            RIDGE: [100, 200, 300, 400],
            "target_load_mw": [0, 0, 0, 0],
        }
    )
    expected = [10, np.nan, 300, 400]
    np.testing.assert_allclose(fixed_switch(frame, ORIGINAL), expected, equal_nan=True)
    frame.target_load_mw = 1e9
    np.testing.assert_allclose(fixed_switch(frame, ORIGINAL), expected, equal_nan=True)
    with pytest.raises(ValueError, match="switch"):
        fixed_switch(frame, ORIGINAL, 5)


def test_audited_fit_reproduces_causal_forecasts_and_rejects_different_cutoff():
    index = pd.date_range("2020-12-01", "2021-01-05", inclusive="left", freq="h", tz="UTC")
    rng = np.random.default_rng(123)
    series = pd.Series(1000 + rng.normal(size=len(index)).cumsum(), index=index)
    series.iloc[400] = np.nan
    fold = {
        "train_start_utc_inclusive": "2020-12-01T00:00:00Z",
        "train_end_utc_exclusive": "2021-01-01T00:00:00Z",
        "validation_start_utc_inclusive": "2021-01-01T00:00:00Z",
        "validation_end_utc_exclusive": "2022-01-01T00:00:00Z",
    }
    cutoff = pd.Timestamp("2020-12-31T00:00:00Z")
    origins = pd.date_range(cutoff, periods=5, freq="h")
    specification = {"order": [1, 1, 0], "seasonal_order": [0, 0, 0, 0], "trend": "n"}
    expected, audit = fit_and_forecast(
        series, fit_origin=cutoff, origins=origins, specification=specification
    )
    assert audit["converged"]
    np.testing.assert_allclose(
        forecast_from_audit(series, fold, origins, specification, audit), expected, rtol=1e-10
    )
    mutated = series.copy()
    mutated.loc[mutated.index >= origins.max()] = 1e9
    np.testing.assert_allclose(
        forecast_from_audit(mutated, fold, origins, specification, audit), expected, rtol=1e-10
    )
    with pytest.raises(ValueError, match="cutoff"):
        forecast_from_audit(
            series,
            fold,
            origins,
            specification,
            {**audit, "fit_origin_ts_utc": "2020-12-30T00:00:00Z"},
        )


def test_optional_complete_combined_artifacts():
    directory = Path("reports/regional_combined_forecast")
    if not (directory / "experiment_summary.json").exists():
        pytest.skip("Full combined experiment has not been generated")
    summary = json.loads((directory / "experiment_summary.json").read_text())
    assert not summary["protected_2024_opened"]
    assert summary["complete_comparison"]
    assert len(summary["regions"]) == 12
    totals = {model: np.zeros(5) for model in LABELS}
    paths = sorted((directory / "predictions").glob("*.parquet"))
    assert len(paths) == 72
    for path in paths:
        frame = pd.read_parquet(path)
        original = pd.read_parquet(
            Path("reports/regional_classical_benchmark/full/predictions") / path.name
        )
        pd.testing.assert_frame_equal(frame[original.columns], original)
        assert frame.target_ts_utc.max() < pd.Timestamp("2024-01-01T00:00:00Z")
        np.testing.assert_allclose(
            frame[HYBRID_ORIGINAL], fixed_switch(frame, ORIGINAL), equal_nan=True
        )
        np.testing.assert_allclose(
            frame[HYBRID_IMPROVED], fixed_switch(frame, IMPROVED), equal_nan=True
        )
        eligible = frame.loc[frame.common_eligible]
        for model in LABELS:
            error = eligible[model] - eligible.target_load_mw
            assert error.notna().all()
            totals[model] += [
                len(error),
                error.abs().sum(),
                np.square(error).sum(),
                error.sum(),
                eligible.target_load_mw.abs().sum(),
            ]
    metrics = pd.read_csv(directory / "overall_metrics.csv").set_index("model")
    for model, (count, absolute, squared, signed, actual) in totals.items():
        row = metrics.loc[model]
        assert row.expected == row.observations == count
        assert row.wape_percent == pytest.approx(100 * absolute / actual)
        assert row.mae_mw == pytest.approx(absolute / count)
        assert row.rmse_mw == pytest.approx(np.sqrt(squared / count))
        assert row.bias_mw == pytest.approx(signed / count)
    for name in [
        "metrics_by_fold",
        "metrics_by_horizon",
        "metrics_by_region",
        "metrics_by_region_horizon",
        "metrics_by_season",
        "metrics_by_target_local_hour",
        "weekly_metrics",
    ]:
        data = pd.read_csv(directory / f"{name}.csv")
        columns = ["expected", "observations", "absolute_error_sum", "absolute_target_sum"]
        sums = data.groupby("model")[columns].sum()
        np.testing.assert_allclose(sums, metrics.loc[sums.index, columns], rtol=1e-10)
    audit = pd.read_json(directory / "fit_audit.json")
    assert len(audit) == 36 and audit.converged.all()
    assert audit.fit_reused.sum() == 9
    assert audit.loc[audit.fit_reused, "reuse_max_prediction_difference_mw"].le(0.001).all()
    assert (
        pd.to_datetime(audit.latest_fit_label_available_ts_utc, utc=True)
        <= pd.to_datetime(audit.fit_origin_ts_utc, utc=True)
    ).all()
