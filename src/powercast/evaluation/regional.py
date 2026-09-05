"""Reproducible regional classical/Ridge comparison on development targets only."""

import argparse
import importlib.metadata
import json
import multiprocessing
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.regional import DEVELOPMENT_END, load_regional_frame
from powercast.features.regional import (
    ALL_OPERATIONAL_FEATURES,
    NO_WEATHER_FEATURES,
    build_horizon_frame,
    ridge_pipeline,
)
from powercast.models.classical import fit_and_forecast

DEFAULT_CONFIG = Path("configs/regional_classical_benchmark.yaml")
RIDGE_MODELS = {
    "ridge_calendar_load": NO_WEATHER_FEATURES,
    "ridge_calendar_load_weather": ALL_OPERATIONAL_FEATURES,
    "regional_ridge_calendar_load": NO_WEATHER_FEATURES,
}
SUM_COLUMNS = [
    "expected",
    "observations",
    "absolute_error_sum",
    "squared_error_sum",
    "error_sum",
    "absolute_target_sum",
    "absolute_error_per_resident_sum",
]


def fit_origin_for_fold(fold):
    """Fit before the earliest origin, including the 24h fold-boundary embargo."""
    start = pd.Timestamp(fold["validation_start_utc_inclusive"])
    end = pd.Timestamp(fold["validation_end_utc_exclusive"])
    train_start = pd.Timestamp(fold["train_start_utc_inclusive"])
    train_end = pd.Timestamp(fold["train_end_utc_exclusive"])
    timestamps = [start, end, train_start, train_end]
    if any(str(t.tz) != "UTC" for t in timestamps):
        raise ValueError("Fold timestamps must be UTC")
    if not train_start < train_end <= start < end <= DEVELOPMENT_END:
        raise ValueError("Invalid chronological fold or protected 2024 target")
    return min(train_end, start - pd.Timedelta(hours=24))


def fitting_mask(frame, fold):
    cutoff = fit_origin_for_fold(fold)
    return (
        frame["target_ts_utc"].ge(pd.Timestamp(fold["train_start_utc_inclusive"]))
        & (frame["target_ts_utc"] + pd.Timedelta(hours=1)).le(cutoff)
        & frame["target_load_mw"].notna()
    )


def metric_components(frame, prediction, group_columns, eligible):
    """Keep the fixed denominator even when a model fails to return a forecast."""
    data = frame.loc[eligible, group_columns].copy()
    actual = frame.loc[eligible, "target_load_mw"].to_numpy(dtype=float)
    forecast = np.asarray(prediction)[np.asarray(eligible)]
    observed = np.isfinite(forecast)
    error = np.where(observed, forecast - actual, 0.0)
    data["expected"] = 1
    data["observations"] = observed.astype(int)
    data["absolute_error_sum"] = np.abs(error)
    data["squared_error_sum"] = error**2
    data["error_sum"] = error
    data["absolute_target_sum"] = np.where(observed, np.abs(actual), 0.0)
    population = frame.loc[eligible, "annual_mean_population"].to_numpy(dtype=float)
    data["absolute_error_per_resident_sum"] = np.abs(error) * 1_000_000 / population
    return data.groupby(group_columns, observed=True, as_index=False)[SUM_COLUMNS].sum()


def aggregate_metrics(components, group_columns):
    data = components.groupby(group_columns, observed=True, as_index=False)[SUM_COLUMNS].sum()
    count = data["observations"].replace(0, np.nan)
    data["mae_mw"] = data["absolute_error_sum"] / count
    data["rmse_mw"] = np.sqrt(data["squared_error_sum"] / count)
    data["bias_mw"] = data["error_sum"] / count
    data["wape_percent"] = (
        100 * data["absolute_error_sum"] / data["absolute_target_sum"].replace(0, np.nan)
    )
    data["mae_watts_per_resident"] = data["absolute_error_per_resident_sum"] / count
    data["forecast_coverage"] = data["observations"] / data["expected"]
    data["comparison_complete"] = data["observations"].eq(data["expected"])
    return data


def ridge_predictions(frame, fold, model, alpha):
    columns = RIDGE_MODELS[model]
    features_valid = frame[columns].notna().all(axis=1)
    train = fitting_mask(frame, fold) & features_valid
    start = pd.Timestamp(fold["validation_start_utc_inclusive"])
    end = pd.Timestamp(fold["validation_end_utc_exclusive"])
    evaluation = frame["target_ts_utc"].ge(start) & frame["target_ts_utc"].lt(end)
    predictions = pd.Series(np.nan, index=frame.index[evaluation], dtype=float)
    groups = sorted(frame["region_code"].unique()) if model.startswith("regional_") else [None]
    audits = []
    for region in groups:
        region_mask = True if region is None else frame["region_code"].eq(region)
        training = train & region_mask
        scoring = evaluation & features_valid & region_mask
        started = time.perf_counter()
        pipeline = ridge_pipeline(columns, alpha)
        pipeline.fit(frame.loc[training, columns], frame.loc[training, "target_load_mw"])
        fit_seconds = time.perf_counter() - started
        started = time.perf_counter()
        if scoring.any():
            predictions.loc[scoring[scoring].index] = pipeline.predict(frame.loc[scoring, columns])
        latest = frame.loc[training, "target_ts_utc"].max()
        audits.append(
            {
                "model": model,
                "region_code": region or "pooled",
                "horizon_hours": int(frame["horizon_hours"].iloc[0]),
                "fit_origin_ts_utc": str(fit_origin_for_fold(fold)),
                "latest_fit_label_ts_utc": str(latest),
                "latest_fit_label_available_ts_utc": str(latest + pd.Timedelta(hours=1)),
                "training_observed_hours": int(training.sum()),
                "fit_seconds": fit_seconds,
                "filter_and_forecast_seconds": time.perf_counter() - started,
                "converged": True,
                "warnings": "",
                "alpha": alpha,
            }
        )
    return predictions.to_numpy(), audits


def classical_task(task):
    """One independent region/model fit with bounded numerical-library threads."""
    region, model, series, fold, origins, specification, maxiter = task
    with threadpool_limits(limits=1):
        try:
            predictions, audit = fit_and_forecast(
                series,
                fit_origin=fit_origin_for_fold(fold),
                origins=origins,
                specification=specification,
                maxiter=maxiter,
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            predictions = None
            audit = {"converged": False, "warnings": str(error)}
    if predictions is None:
        predictions = np.full((len(origins), 24), np.nan)
    return region, model, predictions, audit


def run_benchmark(root: Path, config_path: Path, *, pilot=False):
    started = time.perf_counter()
    config = yaml.safe_load(config_path.read_text())
    experiment = config["experiment"]
    if (
        experiment["status"] != "development_only"
        or experiment["protected_2024_opened"] is not False
        or experiment["horizons"] != 24
        or experiment["load_availability_hours"] != 1
        or experiment["fitting_policy"] != "fixed_parameters_per_fold"
    ):
        raise ValueError("Unsupported or unsafe benchmark contract")
    source_path = root / experiment["source_config"]
    source_config = yaml.safe_load(source_path.read_text())
    folds = source_config["validation"]["folds"]
    for fold in folds:
        fit_origin_for_fold(fold)
    output = root / experiment["output_directory"] / ("pilot" if pilot else "full")
    # A fresh run cannot mix predictions with a previous or interrupted run.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    identity_paths = [
        config_path,
        root / "uv.lock",
        *[
            root / "src/powercast" / p
            for p in [
                "data/regional.py",
                "features/regional.py",
                "models/classical.py",
                "evaluation/regional.py",
            ]
        ],
    ]
    initial_identity = {str(p.relative_to(root)): sha256_file(p) for p in identity_paths}
    frame, quality, source_hashes = load_regional_frame(root, source_path)
    if pilot:
        frame = frame.loc[frame["region_code"].isin(config["pilot"]["regions"])].reset_index(
            drop=True
        )
        folds = [dict(f) for f in folds if f["name"] == config["pilot"]["fold"]]
        for fold in folds:
            fold["validation_end_utc_exclusive"] = str(
                pd.Timestamp(fold["validation_start_utc_inclusive"])
                + pd.Timedelta(days=config["pilot"]["validation_days"])
            )
    if not folds or frame.empty:
        raise ValueError("Empty benchmark selection")
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir()
    quality.to_csv(output / "input_quality.csv", index=False)
    regions = sorted(frame["region_code"].unique())
    specifications = {
        name: spec for name, spec in config["classical_models"].items() if name != "maxiter"
    }
    models = ["weekly_naive", *RIDGE_MODELS, *specifications]
    audits, components, contexts, coverage_records = [], [], [], []
    for fold in folds:
        print(f"Starting {fold['name']} ({'pilot' if pilot else 'full'})", flush=True)
        start = pd.Timestamp(fold["validation_start_utc_inclusive"])
        end = pd.Timestamp(fold["validation_end_utc_exclusive"])
        origins = pd.date_range(start - pd.Timedelta(hours=24), end, freq="h", inclusive="left")
        classical = {}
        tasks = []
        for region in regions:
            series = frame.loc[frame["region_code"].eq(region)].set_index("target_ts_utc")[
                "target_load_mw"
            ]
            series = series.loc[
                series.index >= pd.Timestamp(fold["train_start_utc_inclusive"])
            ].asfreq("h")
            for model, specification in specifications.items():
                tasks.append(
                    (
                        region,
                        model,
                        series,
                        fold,
                        origins,
                        specification,
                        config["classical_models"]["maxiter"],
                    )
                )
        with ProcessPoolExecutor(
            max_workers=int(experiment["classical_workers"]),
            mp_context=multiprocessing.get_context("spawn"),
        ) as executor:
            for region, model, predictions, audit in executor.map(classical_task, tasks):
                print(
                    f"  Finished {model}, region {region}: converged={audit['converged']}",
                    flush=True,
                )
                classical[region, model] = predictions
                audits.append(
                    {**audit, "fold": fold["name"], "region_code": region, "model": model}
                )
        for horizon in range(1, 25):
            horizon_frame = build_horizon_frame(frame, horizon)
            evaluation_mask = horizon_frame["target_ts_utc"].ge(start) & horizon_frame[
                "target_ts_utc"
            ].lt(end)
            evaluation = horizon_frame.loc[evaluation_mask].copy()
            predictions = {"weekly_naive": evaluation["load_target_lag_168h_mw"].to_numpy()}
            for model in RIDGE_MODELS:
                predictions[model], records = ridge_predictions(
                    horizon_frame, fold, model, experiment["ridge_alpha"]
                )
                audits.extend({**r, "fold": fold["name"]} for r in records)
            origin_positions = origins.get_indexer(evaluation["origin_ts_utc"])
            for model in specifications:
                values = np.full(len(evaluation), np.nan)
                for region in regions:
                    mask = evaluation["region_code"].eq(region).to_numpy()
                    values[mask] = classical[region, model][origin_positions[mask], horizon - 1]
                predictions[model] = values
            observed = evaluation["target_load_mw"].notna()
            common = observed & evaluation[ALL_OPERATIONAL_FEATURES].notna().all(axis=1)
            evaluation["fold"] = fold["name"]
            local = evaluation["target_ts_utc"].dt.tz_convert("Europe/Paris")
            evaluation["season"] = local.dt.month.map(
                {
                    12: "winter",
                    1: "winter",
                    2: "winter",
                    3: "spring",
                    4: "spring",
                    5: "spring",
                    6: "summer",
                    7: "summer",
                    8: "summer",
                    9: "autumn",
                    10: "autumn",
                    11: "autumn",
                }
            )
            for model, values in predictions.items():
                evaluation["model"] = model
                components.append(
                    metric_components(
                        evaluation,
                        values,
                        ["model", "fold", "region_code", "horizon_hours"],
                        common,
                    )
                )
                contexts.append(
                    metric_components(
                        evaluation,
                        values,
                        [
                            "model",
                            "fold",
                            "season",
                            "target_local_hour",
                            "target_is_public_holiday",
                        ],
                        common,
                    )
                )
                coverage_records.append(
                    {
                        "model": model,
                        "fold": fold["name"],
                        "horizon_hours": horizon,
                        "target_rows": len(evaluation),
                        "observed_target_rows": int(observed.sum()),
                        "common_eligible_rows": int(common.sum()),
                        "forecasts_on_observed_targets": int(
                            (observed & np.isfinite(values)).sum()
                        ),
                        "forecasts_on_common_rows": int((common & np.isfinite(values)).sum()),
                    }
                )
            saved = evaluation[
                [
                    "region_code",
                    "origin_ts_utc",
                    "target_ts_utc",
                    "horizon_hours",
                    "target_load_mw",
                    "annual_mean_population",
                    "fold",
                ]
            ].copy()
            saved["common_eligible"] = common
            for model, values in predictions.items():
                saved[model] = values
            saved.to_parquet(
                output / "predictions" / f"{fold['name']}_h{horizon:02d}.parquet", index=False
            )
            print(
                f"  Horizon {horizon:02d}: {int(common.sum()):,} common eligible rows", flush=True
            )
        pd.DataFrame(audits).to_json(output / "fit_audit.json", orient="records", indent=2)
    component_table = pd.concat(components, ignore_index=True)
    component_table.to_csv(output / "metric_components.csv", index=False)
    for name, groups in {
        "overall_metrics": ["model"],
        "metrics_by_fold": ["model", "fold"],
        "metrics_by_horizon": ["model", "horizon_hours"],
        "metrics_by_region": ["model", "region_code"],
        "metrics_by_region_horizon": ["model", "region_code", "horizon_hours"],
    }.items():
        aggregate_metrics(component_table, groups).to_csv(output / f"{name}.csv", index=False)
    context_table = pd.concat(contexts, ignore_index=True)
    for column in ["season", "target_local_hour", "target_is_public_holiday"]:
        aggregate_metrics(context_table, ["model", column]).to_csv(
            output / f"metrics_by_{column}.csv", index=False
        )
    pd.DataFrame(coverage_records).to_csv(output / "coverage.csv", index=False)
    regional = aggregate_metrics(component_table, ["model", "region_code"])
    overall = aggregate_metrics(component_table, ["model"])
    overall = overall.merge(
        regional.groupby("model")["wape_percent"].mean().rename("macro_region_wape_percent"),
        on="model",
    )
    overall.to_csv(output / "overall_metrics.csv", index=False)
    for name, checksum in initial_identity.items():
        if sha256_file(root / name) != checksum:
            raise RuntimeError(f"Code or configuration changed during the run: {name}")
    source_hashes.update(initial_identity)
    summary = {
        "experiment": experiment["name"],
        "scope": "pilot" if pilot else "full_development",
        "protected_2024_opened": False,
        "regions": regions,
        "folds": folds,
        "models": models,
        "specification": config,
        "source_sha256": source_hashes,
        "runtime_seconds": time.perf_counter() - started,
        "python": sys.version,
        "machine": platform.machine(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in [
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "statsmodels",
                "pyarrow",
            ]
        },
        "complete_comparison": bool(overall["comparison_complete"].all()),
        "failed_classical_fits": sum(not a["converged"] for a in audits),
        "overall_metrics": json.loads(overall.to_json(orient="records")),
        "limitations": [
            "Development comparison; Ridge alpha was previously selected using 2021-2023.",
            "ARIMA/SARIMA orders are fixed diagnostic candidates, not optimized families.",
            "Consolidated/definitive historical load is a vintage proxy, not real-time revisions.",
            "Weather uses the existing conservative 48-hour availability assumption.",
            "Pilot results are engineering checks and cannot rank models for deployment.",
            "Daily SARIMA seasonality is 24 elapsed UTC hours, not a French civil day.",
        ],
    }
    write_json_atomic(summary, output / "experiment_summary.json")
    print(
        overall[["model", "wape_percent", "mae_mw", "forecast_coverage"]].to_string(index=False),
        flush=True,
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--pilot", action="store_true", help="Three regions, first seven days of 2021"
    )
    args = parser.parse_args(argv)
    with threadpool_limits(limits=1):
        summary = run_benchmark(Path.cwd(), args.config.resolve(), pilot=args.pilot)
    return 0 if summary["complete_comparison"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
