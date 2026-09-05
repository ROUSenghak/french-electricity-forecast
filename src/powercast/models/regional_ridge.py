"""Fit the existing regional Ridge pipeline and export a historical replay bundle."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from powercast.features.regional import (
    ALL_OPERATIONAL_FEATURES,
    NO_WEATHER_FEATURES,
    build_horizon_frame,
    ridge_pipeline,
)


def fit_horizon(frame, fold, region, *, weather=False, common_training=False, alpha=100.0):
    """Fit one region/horizon; optionally match training support across weather variants."""
    # Reuse the benchmark's fitting policy without adding evaluation dependencies to serving.
    from powercast.evaluation.regional import fit_origin_for_fold, fitting_mask

    columns = ALL_OPERATIONAL_FEATURES if weather else NO_WEATHER_FEATURES
    required = ALL_OPERATIONAL_FEATURES if common_training else columns
    mask = fitting_mask(frame, fold) & frame.region_code.eq(region)
    mask &= np.isfinite(frame[[c for c in required if c != "region_code"]]).all(axis=1)
    if not mask.any():
        raise ValueError("No complete training rows for the requested region and fold")
    pipeline = ridge_pipeline(columns, alpha)
    with threadpool_limits(limits=1):
        pipeline.fit(frame.loc[mask, columns], frame.loc[mask, "target_load_mw"])
    latest = frame.loc[mask, "target_ts_utc"].max()
    return pipeline, {
        "region_code": region,
        "horizon_hours": int(frame.horizon_hours.iloc[0]),
        "fold": fold["name"],
        "alpha": float(alpha),
        "weather": weather,
        "common_training": common_training,
        "training_observed_hours": int(mask.sum()),
        "fit_origin_ts_utc": str(fit_origin_for_fold(fold)),
        "latest_fit_label_ts_utc": str(latest),
        "latest_fit_label_available_ts_utc": str(latest + pd.Timedelta(hours=1)),
    }


def train_bundle(root, output, region="11", fold_name="validation_2023", example_origin=None):
    """Export all 24 baseline pipelines using the unchanged full-benchmark specification."""
    from powercast.data.regional import load_regional_frame
    from powercast.serving.regional_ridge import prepare_context, save_bundle

    config_path = root / "configs/regional_forecast_experiment.yaml"
    config = yaml.safe_load(config_path.read_text())
    folds = {f["name"]: f for f in config["validation"]["folds"]}
    if fold_name not in folds or region not in config["regions"]["station_by_region"]:
        raise ValueError("Choose a configured development fold and region")
    if output.exists():
        raise FileExistsError("Choose a new bundle directory; existing bundles are immutable")
    frame, _, sources = load_regional_frame(root, config_path)
    frame = frame.loc[frame.region_code.eq(region)].copy()
    models, audits = {}, []
    for horizon in range(1, 25):
        model, audit = fit_horizon(build_horizon_frame(frame, horizon), folds[fold_name], region)
        models[horizon] = model
        audits.append(audit)
    example = prepare_context(frame, example_origin, region) if example_origin else None
    save_bundle(output, models, region, folds[fold_name], audits, sources, example)
    print(f"Saved 24 Ridge pipelines to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", default="11")
    parser.add_argument("--fold", default="validation_2023")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--example-origin", default="2023-01-10T00:00:00Z")
    args = parser.parse_args()
    train_bundle(Path.cwd(), args.output, args.region, args.fold, args.example_origin)


if __name__ == "__main__":
    main()
