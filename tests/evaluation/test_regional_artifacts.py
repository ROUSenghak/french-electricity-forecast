"""Independent reconciliation of optional locally generated benchmark evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_saved_benchmark_metrics_reconcile_with_predictions():
    directory = Path("reports/regional_classical_benchmark/full")
    summary_path = directory / "experiment_summary.json"
    if not summary_path.exists():
        pytest.skip("Full regional benchmark has not been generated")
    summary = json.loads(summary_path.read_text())
    assert summary["scope"] == "full_development"
    assert not summary["protected_2024_opened"]
    assert summary["complete_comparison"]
    models = summary["models"]
    totals = {model: np.zeros(5) for model in models}
    expected_rows = 0
    observed_rows = 0
    for fold in summary["folds"]:
        hours = pd.date_range(
            fold["validation_start_utc_inclusive"],
            fold["validation_end_utc_exclusive"],
            inclusive="left",
            freq="h",
        )
        expected_rows += len(hours) * len(summary["regions"]) * 24
    paths = sorted((directory / "predictions").glob("*.parquet"))
    assert len(paths) == len(summary["folds"]) * 24
    for path in paths:
        frame = pd.read_parquet(path)
        assert not frame.duplicated(["region_code", "origin_ts_utc", "horizon_hours"]).any()
        assert frame.target_ts_utc.max() < pd.Timestamp("2024-01-01T00:00:00Z")
        assert (frame.origin_ts_utc + pd.to_timedelta(frame.horizon_hours, unit="h")).equals(
            frame.target_ts_utc
        )
        assert frame.horizon_hours.nunique() == 1
        assert frame.region_code.nunique() == len(summary["regions"])
        observed_rows += len(frame)
        eligible = frame.loc[frame.common_eligible]
        assert eligible.target_load_mw.notna().all()
        actual = eligible.target_load_mw.to_numpy()
        for model in models:
            predictions = eligible[model].to_numpy()
            assert np.isfinite(predictions).all()
            errors = predictions - actual
            totals[model] += [
                len(actual),
                np.abs(errors).sum(),
                np.square(errors).sum(),
                errors.sum(),
                np.abs(actual).sum(),
            ]
    assert observed_rows == expected_rows
    metrics = pd.read_csv(directory / "overall_metrics.csv").set_index("model")
    assert len({int(values[0]) for values in totals.values()}) == 1
    for model, (count, absolute, squared, signed, denominator) in totals.items():
        row = metrics.loc[model]
        assert row.observations == count == row.expected
        assert row.mae_mw == pytest.approx(absolute / count)
        assert row.rmse_mw == pytest.approx(np.sqrt(squared / count))
        assert row.bias_mw == pytest.approx(signed / count)
        assert row.wape_percent == pytest.approx(100 * absolute / denominator)
    for name in [
        "metrics_by_fold",
        "metrics_by_horizon",
        "metrics_by_region",
        "metrics_by_region_horizon",
        "metrics_by_season",
        "metrics_by_target_local_hour",
        "metrics_by_target_is_public_holiday",
    ]:
        breakdown = pd.read_csv(directory / f"{name}.csv")
        sums = breakdown.groupby("model")[
            [
                "observations",
                "expected",
                "absolute_error_sum",
                "squared_error_sum",
                "error_sum",
                "absolute_target_sum",
            ]
        ].sum()
        for model in models:
            np.testing.assert_allclose(
                sums.loc[model].to_numpy(dtype=float),
                metrics.loc[model, sums.columns].to_numpy(dtype=float),
                rtol=1e-10,
            )
    regional = pd.read_csv(directory / "metrics_by_region.csv")
    macro = regional.groupby("model").wape_percent.mean()
    for model in models:
        assert metrics.loc[model, "macro_region_wape_percent"] == pytest.approx(macro[model])
    audits = pd.read_json(directory / "fit_audit.json")
    assert audits.converged.all()
    assert (
        pd.to_datetime(audits.latest_fit_label_available_ts_utc, utc=True)
        <= pd.to_datetime(audits.fit_origin_ts_utc, utc=True)
    ).all()
