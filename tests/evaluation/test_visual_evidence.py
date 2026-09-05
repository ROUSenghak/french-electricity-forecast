"""Protect the comparison grain and the arithmetic behind visual evidence."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powercast.evaluation.visual_evidence import LABELS, validate_predictions, weekly_components


def sample_predictions():
    times = pd.date_range("2023-01-02", periods=2, freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "target_ts_utc": times,
            "origin_ts_utc": times - pd.Timedelta(hours=24),
            "horizon_hours": 24,
            "fold": "validation_2023",
            "target_load_mw": [10.0, 100.0],
            "common_eligible": True,
        }
    )
    for model in LABELS:
        frame[model] = [20.0, 100.0]
    return frame


def test_weekly_wape_uses_ratio_of_sums_and_fixed_eligibility():
    frame = sample_predictions()
    components = weekly_components(frame)
    assert len(components) == len(LABELS)
    assert components.observations.eq(2).all()
    assert (100 * components.absolute_error_sum / components.absolute_target_sum).iloc[0] == (
        pytest.approx(100 * 10 / 110)
    )
    # A missing forecast on an excluded row is allowed, but cannot change the denominator.
    frame.loc[1, "common_eligible"] = False
    frame.loc[1, "arima_210"] = np.nan
    assert weekly_components(frame).observations.eq(1).all()
    frame.loc[1, "common_eligible"] = True
    with pytest.raises(ValueError, match="missing"):
        weekly_components(frame)


def test_visual_evidence_rejects_duplicate_misaligned_and_holdout_rows():
    frame = sample_predictions()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_predictions(pd.concat([frame, frame]))
    changed = frame.copy()
    changed["origin_ts_utc"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="align"):
        validate_predictions(changed)
    changed = frame.copy()
    changed["target_ts_utc"] += pd.Timedelta(days=365)
    with pytest.raises(ValueError, match="2024"):
        validate_predictions(changed)


def test_optional_parameter_study_reconciles_with_saved_evidence():
    directory = Path("reports/regional_classical_benchmark/parameter_study")
    if not (directory / "study_summary.json").exists():
        pytest.skip("Bounded parameter study has not been generated")
    summary = json.loads((directory / "study_summary.json").read_text())
    assert not summary["protected_2024_opened"]
    overall = pd.read_csv(directory / "overall_metrics.csv")
    parts = pd.read_csv(directory / "metric_components.csv")
    groups = ["cohort", "model", "alpha"]
    sums = parts.groupby(groups)[
        ["expected", "observations", "absolute_error_sum", "absolute_target_sum"]
    ].sum()
    for key, row in overall.set_index(groups).iterrows():
        component = sums.loc[key]
        assert row.expected == component.expected
        assert row.observations == component.observations
        assert row.wape_percent == pytest.approx(
            100 * component.absolute_error_sum / component.absolute_target_sum
        )
    # Refit alpha 100 must reproduce the existing benchmark at these exact horizons.
    baseline = pd.read_csv("reports/regional_classical_benchmark/full/metric_components.csv")
    baseline = baseline.loc[baseline.horizon_hours.isin(summary["config"]["horizons"])]
    for model in overall.loc[overall.cohort.eq("ridge_12_regions"), "model"].unique():
        old = baseline.loc[baseline.model.eq(model)]
        new = parts.loc[parts.model.eq(model) & parts.alpha.eq(100)]
        columns = ["expected", "observations", "absolute_error_sum", "absolute_target_sum"]
        np.testing.assert_allclose(new[columns].sum(), old[columns].sum(), rtol=1e-9)
    totals = {model: np.zeros(3) for model in summary["config"]["classical_models"]}
    paths = sorted((directory / "predictions").glob("*.parquet"))
    assert len(paths) == len(summary["folds"]) * len(summary["config"]["horizons"])
    for path in paths:
        frame = pd.read_parquet(path)
        assert not frame.duplicated(["region_code", "origin_ts_utc", "horizon_hours"]).any()
        assert frame.target_ts_utc.max() < pd.Timestamp("2024-01-01T00:00:00Z")
        assert (frame.origin_ts_utc + pd.to_timedelta(frame.horizon_hours, unit="h")).equals(
            frame.target_ts_utc
        )
        eligible = frame.loc[frame.common_eligible]
        for model in totals:
            valid = eligible[model].notna()
            error = eligible.loc[valid, model] - eligible.loc[valid, "target_load_mw"]
            totals[model] += [
                valid.sum(),
                np.abs(error).sum(),
                eligible.loc[valid, "target_load_mw"].abs().sum(),
            ]
    classical = overall.loc[overall.cohort.eq("classical_3_regions")].set_index("model")
    for model, values in totals.items():
        np.testing.assert_allclose(
            values,
            classical.loc[
                model, ["observations", "absolute_error_sum", "absolute_target_sum"]
            ].to_numpy(dtype=float),
        )
    audits = pd.read_json(directory / "fit_audit.json")
    successful = audits.loc[audits.converged]
    assert (
        pd.to_datetime(successful.latest_fit_label_available_ts_utc, utc=True)
        <= pd.to_datetime(successful.fit_origin_ts_utc, utc=True)
    ).all()
