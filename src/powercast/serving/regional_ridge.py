"""Load trusted local Ridge bundles and predict from a small historical replay context."""

import argparse
import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.features.regional import (
    CALENDAR_FEATURES,
    NO_WEATHER_FEATURES,
    build_horizon_frame,
)

FORMAT_VERSION = 1
END = pd.Timestamp("2024-01-01T00:00:00Z")


def utc_origin(value):
    origin = pd.Timestamp(value)
    if origin.tzinfo is None:
        raise ValueError("Forecast origin must include a timezone")
    origin = origin.tz_convert("UTC")
    if origin != origin.floor("h"):
        raise ValueError("Forecast origin must be an exact hour")
    if origin + pd.Timedelta(hours=24) >= END:
        raise ValueError("This replay bundle cannot forecast protected 2024 targets")
    return origin


def prepare_context(frame, origin, region):
    """Keep 168 past hours and future calendar only; remove every unavailable load label."""
    origin = utc_origin(origin)
    times = pd.date_range(
        origin - pd.Timedelta(hours=168), origin + pd.Timedelta(hours=24), freq="h"
    )
    columns = ["region_code", "target_ts_utc", "target_load_mw", *CALENDAR_FEATURES]
    context = frame.loc[frame.region_code.eq(region), columns].copy()
    if str(context.target_ts_utc.dt.tz) != "UTC":
        raise ValueError("Context timestamps must use UTC")
    context = context.loc[context.target_ts_utc.between(times.min(), times.max())]
    context = context.sort_values("target_ts_utc").reset_index(drop=True)
    if not pd.DatetimeIndex(context.target_ts_utc).equals(times):
        raise ValueError("Context must contain the complete unique UTC grid from o-168h to o+24h")
    context.loc[context.target_ts_utc.ge(origin), "target_load_mw"] = np.nan
    return context


def origin_features(context, origin, region):
    """Use the research feature builder after masking future labels and rebuilding windows."""
    origin = utc_origin(origin)
    frame = prepare_context(context, origin, region)
    frame["region_name"] = region
    frame["target_local_hour"] = frame.target_ts_utc.dt.tz_convert("Europe/Paris").dt.hour
    frame["target_year_utc"] = frame.target_ts_utc.dt.year
    frame["annual_mean_population"] = np.nan  # reporting metadata, never a predictor
    for window in (24, 168):
        frame[f"load_roll_{window}h_mean_at_t"] = frame.target_load_mw.rolling(window).mean()
    # The shared builder creates weather columns, but this bundle's allow-list excludes them.
    frame["temperature_c"] = np.nan
    for operation in ("mean", "min", "max"):
        frame[f"temperature_roll_24h_{operation}_at_t"] = np.nan
    rows = []
    for horizon in range(1, 25):
        built = build_horizon_frame(frame, horizon)
        rows.append(built.loc[built.origin_ts_utc.eq(origin)])
    features = pd.concat(rows, ignore_index=True)
    numeric = [c for c in NO_WEATHER_FEATURES if c != "region_code"]
    if not np.isfinite(features[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite required inputs; no load imputation is permitted")
    return features[["origin_ts_utc", "target_ts_utc", "horizon_hours", *NO_WEATHER_FEATURES]]


def predict_models(models, features):
    predictions = []
    with threadpool_limits(limits=1):
        for horizon in range(1, 25):
            row = features.loc[features.horizon_hours.eq(horizon)]
            predictions.append(float(models[horizon].predict(row[NO_WEATHER_FEATURES])[0]))
    if not np.isfinite(predictions).all():
        raise ValueError("Model produced nonfinite predictions")
    result = features[["region_code", "origin_ts_utc", "target_ts_utc", "horizon_hours"]].copy()
    result["prediction_mw"] = predictions
    return result


def save_bundle(output, models, region, fold, audits, sources, example=None):
    """Atomically save preprocessing and fitted estimators together, with a checked manifest."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new bundle directory")
    if set(models) != set(range(1, 25)) or len(audits) != 24:
        raise ValueError("A bundle requires all 24 fitted horizon models and audits")
    if {a["horizon_hours"] for a in audits} != set(models) or any(
        a["region_code"] != region
        or a["fold"] != fold["name"]
        or a["alpha"] != 100.0
        or a["weather"]
        or a["common_training"]
        for a in audits
    ):
        raise ValueError(
            "This bundle preserves the original regional Ridge alpha-100 specification"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        joblib.dump(models, staging / "models.joblib", compress=3)
        manifest = {
            "format_version": FORMAT_VERSION,
            "mode": "historical_development_replay",
            "model": "regional_ridge_calendar_load",
            "region_code": region,
            "alpha": 100.0,
            "horizons": list(range(1, 25)),
            "feature_names": NO_WEATHER_FEATURES,
            "fold": fold,
            "fit_origin_ts_utc": audits[0]["fit_origin_ts_utc"],
            "fit_audit": audits,
            "source_sha256": sources,
            "implementation_sha256": {
                str(p.relative_to(Path(__file__).parents[2])): sha256_file(p)
                for p in (Path(__file__), Path(__file__).parents[1] / "models/regional_ridge.py")
            },
            "feature_builder_sha256": sha256_file(
                Path(__file__).parents[1] / "features/regional.py"
            ),
            "versions": {
                p: importlib.metadata.version(p)
                for p in ("scikit-learn", "numpy", "pandas", "joblib")
            },
            "files_sha256": {"models.joblib": sha256_file(staging / "models.joblib")},
        }
        if example is not None:
            origin = example.target_ts_utc.min() + pd.Timedelta(hours=168)
            if origin < pd.Timestamp(manifest["fit_origin_ts_utc"]):
                raise ValueError("Example predates model availability")
            example.to_parquet(staging / "example_context.parquet", index=False)
            expected = predict_models(models, origin_features(example, origin, region))
            expected.to_csv(staging / "example_expected.csv", index=False)
            manifest["example_origin_ts_utc"] = str(origin)
            for name in ("example_context.parquet", "example_expected.csv"):
                manifest["files_sha256"][name] = sha256_file(staging / name)
        write_json_atomic(manifest, staging / "manifest.json")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise


def load_bundle(directory):
    """Load a locally trusted joblib artifact after integrity and compatibility checks."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["format_version"] != FORMAT_VERSION
        or manifest["feature_names"] != NO_WEATHER_FEATURES
    ):
        raise ValueError("Unsupported bundle format or feature schema")
    if manifest["mode"] != "historical_development_replay":
        raise ValueError("Unsupported bundle mode")
    for package, version in manifest["versions"].items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"Bundle requires {package}=={version}")
    if manifest["feature_builder_sha256"] != sha256_file(
        Path(__file__).parents[1] / "features/regional.py"
    ):
        raise ValueError("Feature builder differs from training")
    for name, expected in manifest["files_sha256"].items():
        if Path(name).name != name or sha256_file(directory / name) != expected:
            raise ValueError("Bundle file integrity check failed")
    models = joblib.load(directory / "models.joblib")
    if set(models) != set(range(1, 25)):
        raise ValueError("Bundle is missing horizon models")
    for model in models.values():
        if list(model.feature_names_in_) != NO_WEATHER_FEATURES:
            raise ValueError("Fitted model feature schema differs")
    return models, manifest


def predict_bundle(directory, context, origin):
    models, manifest = load_bundle(directory)
    origin = utc_origin(origin)
    if origin < pd.Timestamp(manifest["fit_origin_ts_utc"]):
        raise ValueError("Forecast origin predates model availability")
    features = origin_features(context, origin, manifest["region_code"])
    result = predict_models(models, features)
    result["model_id"] = sha256_file(Path(directory) / "manifest.json")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new prediction output path")
    result = predict_bundle(args.bundle, pd.read_parquet(args.context), args.origin)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
