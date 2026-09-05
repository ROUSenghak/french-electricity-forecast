"""Independently reconcile optional full weather evidence and the packaged replay example."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powercast.evaluation.regional_weather import CONTROL, LABELS, REFERENCE, WEATHER


def test_optional_complete_regional_weather_artifacts():
    directory = Path("reports/regional_weather_comparison")
    if not (directory / "experiment_summary.json").exists():
        pytest.skip("Full weather comparison has not been generated")
    summary = json.loads((directory / "experiment_summary.json").read_text())
    assert summary["scope"] == "full_development_regional_weather"
    assert summary["complete_comparison"] and not summary["protected_2024_opened"]
    assert summary["fits"] == 1728
    paths = sorted((directory / "predictions").glob("*.parquet"))
    assert len(paths) == 72
    totals = {m: np.zeros(5) for m in LABELS}
    for path in paths:
        original = pd.read_parquet(
            Path("reports/regional_classical_benchmark/full/predictions") / path.name
        )
        frame = pd.read_parquet(path)
        pd.testing.assert_frame_equal(original, frame[original.columns])
        assert frame.target_ts_utc.max() < pd.Timestamp("2024-01-01T00:00:00Z")
        common = frame.loc[frame.common_eligible]
        for model in LABELS:
            error = common[model] - common.target_load_mw
            assert np.isfinite(error).all()
            totals[model] += [
                len(error),
                error.abs().sum(),
                np.square(error).sum(),
                error.sum(),
                common.target_load_mw.abs().sum(),
            ]
    metrics = pd.read_csv(directory / "overall_metrics.csv").set_index("model")
    for model, (n, absolute, squared, signed, actual) in totals.items():
        row = metrics.loc[model]
        assert row.expected == row.observations == n
        assert row.wape_percent == pytest.approx(100 * absolute / actual)
        assert row.mae_mw == pytest.approx(absolute / n)
        assert row.rmse_mw == pytest.approx(np.sqrt(squared / n))
        assert row.bias_mw == pytest.approx(signed / n)
    previous = pd.read_csv("reports/regional_classical_benchmark/full/overall_metrics.csv")
    assert metrics.loc[REFERENCE, "wape_percent"] == pytest.approx(
        previous.set_index("model").loc[REFERENCE, "wape_percent"]
    )
    audit = pd.read_csv(directory / "fit_audit.csv")
    paired = audit.pivot(
        index=["fold", "region_code", "horizon_hours"],
        columns="model",
        values="training_observed_hours",
    )
    assert len(paired) == 864 and paired[CONTROL].eq(paired[WEATHER]).all()
    assert audit.common_training.all() and audit.alpha.eq(100).all()
    assert (
        pd.to_datetime(audit.latest_fit_label_available_ts_utc, utc=True)
        <= pd.to_datetime(audit.fit_origin_ts_utc, utc=True)
    ).all()
    for name in [
        "metrics_by_fold",
        "metrics_by_horizon",
        "metrics_by_region",
        "metrics_by_region_horizon",
        "weekly_metrics",
    ]:
        components = pd.read_csv(directory / f"{name}.csv")
        columns = ["expected", "observations", "absolute_error_sum", "absolute_target_sum"]
        sums = components.groupby("model")[columns].sum()
        np.testing.assert_allclose(sums, metrics.loc[sums.index, columns], rtol=1e-10)


def test_optional_packaged_replay_matches_original_benchmark():
    bundle = Path("artifacts/regional_ridge/ile_de_france_2023")
    output = Path("reports/regional_ridge_replay/predictions.csv")
    if not (bundle / "manifest.json").exists() or not output.exists():
        pytest.skip("Packaged real-data replay has not been generated")
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert len(manifest["fit_audit"]) == 24
    prediction = pd.read_csv(output, parse_dates=["origin_ts_utc", "target_ts_utc"])
    expected = pd.read_csv(bundle / "example_expected.csv")
    np.testing.assert_allclose(prediction.prediction_mw, expected.prediction_mw, rtol=1e-12)
    for row in prediction.itertuples():
        source = pd.read_parquet(
            "reports/regional_classical_benchmark/full/predictions/"
            f"validation_2023_h{row.horizon_hours:02d}.parquet"
        )
        match = source.loc[source.region_code.eq("11") & source.origin_ts_utc.eq(row.origin_ts_utc)]
        assert len(match) == 1
        assert row.prediction_mw == pytest.approx(match[REFERENCE].iloc[0], rel=1e-10)
    context = pd.read_parquet(bundle / "example_context.parquet")
    origin = pd.Timestamp(manifest["example_origin_ts_utc"])
    assert context.loc[context.target_ts_utc.ge(origin), "target_load_mw"].isna().all()
