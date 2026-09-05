"""Run bounded parameter sensitivity with the benchmark's corrected fitting rules."""

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.regional import load_regional_frame
from powercast.evaluation.regional import (
    RIDGE_MODELS,
    aggregate_metrics,
    classical_task,
    fit_origin_for_fold,
    metric_components,
    ridge_predictions,
)
from powercast.features.regional import ALL_OPERATIONAL_FEATURES, build_horizon_frame


def save_innovations(series, fold, specification, audit, destination):
    """Training-only one-step innovations; reuse fitted parameters, never refit."""
    if not audit["converged"]:
        return
    training = series.loc[series.index < fit_origin_for_fold(fold)]
    normalized = (training - training.mean()) / training.std()
    model = SARIMAX(
        normalized,
        order=tuple(specification["order"]),
        seasonal_order=tuple(specification["seasonal_order"]),
        trend=specification["trend"],
        simple_differencing=False,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    result = model.filter([audit["parameters"][name] for name in model.param_names])
    innovations = result.filter_results.standardized_forecasts_error[0].copy()
    innovations[: max(result.loglikelihood_burn, 168)] = np.nan
    innovations[training.isna()] = np.nan
    pd.DataFrame({"target_ts_utc": training.index, "innovation": innovations}).to_parquet(
        destination, index=False
    )


def run(root, config_path):
    started = time.perf_counter()
    config = yaml.safe_load(config_path.read_text())
    horizons = config["horizons"]
    if (
        not horizons
        or len(set(horizons)) != len(horizons)
        or not all(isinstance(h, int) and 1 <= h <= 24 for h in horizons)
    ):
        raise ValueError("Study horizons must be distinct integers in 1..24")
    if not config["ridge_alphas"] or any(a <= 0 for a in config["ridge_alphas"]):
        raise ValueError("Ridge alphas must be positive")
    source_path = root / config["source_config"]
    source = yaml.safe_load(source_path.read_text())
    folds = source["validation"]["folds"]
    for fold in folds:
        fit_origin_for_fold(fold)
    output = root / config["output_directory"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    identity_paths = [
        config_path,
        Path(__file__).resolve(),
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
    identity = {str(p.relative_to(root)): sha256_file(p) for p in identity_paths}
    print("Loading verified 2017–2023 development inputs", flush=True)
    frame, _, hashes = load_regional_frame(root, source_path)
    regions = sorted(frame.region_code.unique())
    if not set(config["classical_regions"]) <= set(regions):
        raise ValueError("Unknown classical region")
    output.mkdir(parents=True)
    (output / "predictions").mkdir()
    components, audits = [], []
    # Same complete-predictor denominator for every candidate within each study cohort.
    for fold in folds:
        start = pd.Timestamp(fold["validation_start_utc_inclusive"])
        end = pd.Timestamp(fold["validation_end_utc_exclusive"])
        origins = pd.date_range(start - pd.Timedelta(hours=24), end, inclusive="left", freq="h")
        tasks = []
        for region in config["classical_regions"]:
            series = (
                frame.loc[frame.region_code.eq(region)]
                .set_index("target_ts_utc")["target_load_mw"]
                .loc[pd.Timestamp(fold["train_start_utc_inclusive"]) :]
                .asfreq("h")
            )
            for name, specification in config["classical_models"].items():
                tasks.append(
                    (region, name, series, fold, origins, specification, config["maxiter"])
                )
        classical = {}
        with ProcessPoolExecutor(
            max_workers=config["workers"], mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            futures = {executor.submit(classical_task, task): task for task in tasks}
            for future in as_completed(futures):
                region, name, predictions, audit = future.result()
                classical[region, name] = predictions
                audits.append(
                    {
                        **audit,
                        "fold": fold["name"],
                        "region_code": region,
                        "model": name,
                        "alpha": 0.0,
                        "cohort": "classical_3_regions",
                    }
                )
                print(
                    f"{fold['name']} {name} region {region}: converged={audit['converged']}",
                    flush=True,
                )
                if (
                    region == "11"
                    and fold == folds[-1]
                    and name in ("arima_210", "sarima_100_100_24")
                ):
                    task = futures[future]
                    with threadpool_limits(limits=1):
                        save_innovations(
                            task[2], fold, task[5], audit, output / f"innovations_{name}.parquet"
                        )
        for horizon in horizons:
            built = build_horizon_frame(frame, horizon)
            evaluation = built.loc[
                built.target_ts_utc.ge(start) & built.target_ts_utc.lt(end)
            ].copy()
            evaluation["fold"] = fold["name"]
            common = evaluation.target_load_mw.notna() & evaluation[
                ALL_OPERATIONAL_FEATURES
            ].notna().all(axis=1)
            positions = origins.get_indexer(evaluation.origin_ts_utc)
            saved = evaluation[
                [
                    "region_code",
                    "target_ts_utc",
                    "origin_ts_utc",
                    "horizon_hours",
                    "target_load_mw",
                    "fold",
                ]
            ].copy()
            saved["common_eligible"] = common
            for name in config["classical_models"]:
                values = np.full(len(evaluation), np.nan)
                for region in config["classical_regions"]:
                    selected = evaluation.region_code.eq(region).to_numpy()
                    values[selected] = classical[region, name][positions[selected], horizon - 1]
                evaluation["model"], evaluation["alpha"] = name, 0.0
                evaluation["cohort"] = "classical_3_regions"
                components.append(
                    metric_components(
                        evaluation,
                        values,
                        ["cohort", "model", "alpha", "fold", "horizon_hours", "region_code"],
                        common & evaluation.region_code.isin(config["classical_regions"]),
                    )
                )
                saved[name] = values
            saved.loc[saved.region_code.isin(config["classical_regions"])].to_parquet(
                output / "predictions" / f"{fold['name']}_h{horizon:02d}.parquet", index=False
            )
            for name in RIDGE_MODELS:
                for alpha in config["ridge_alphas"]:
                    with threadpool_limits(limits=1):
                        predictions, records = ridge_predictions(built, fold, name, alpha)
                    evaluation["model"], evaluation["alpha"] = name, float(alpha)
                    evaluation["cohort"] = "ridge_12_regions"
                    components.append(
                        metric_components(
                            evaluation,
                            predictions,
                            ["cohort", "model", "alpha", "fold", "horizon_hours", "region_code"],
                            common,
                        )
                    )
                    audits.extend(
                        {**r, "fold": fold["name"], "cohort": "ridge_12_regions"} for r in records
                    )
            print(f"{fold['name']} horizon {horizon}: Ridge alpha sweep complete", flush=True)
        pd.DataFrame(audits).to_json(output / "fit_audit.json", orient="records", indent=2)
        pd.concat(components).to_csv(output / "metric_components.csv", index=False)
    table = pd.concat(components, ignore_index=True)
    for name, groups in {
        "overall_metrics": ["cohort", "model", "alpha"],
        "metrics_by_fold": ["cohort", "model", "alpha", "fold"],
        "metrics_by_horizon": ["cohort", "model", "alpha", "horizon_hours"],
        "metrics_by_region": ["cohort", "model", "alpha", "region_code"],
    }.items():
        aggregate_metrics(table, groups).to_csv(output / f"{name}.csv", index=False)
    for name, expected in identity.items():
        if sha256_file(root / name) != expected:
            raise RuntimeError(f"Implementation changed during study: {name}")
    hashes.update(identity)
    write_json_atomic(
        {
            "scope": "bounded_development_sensitivity",
            "config": config,
            "folds": folds,
            "ridge_regions": regions,
            "source_sha256": hashes,
            "runtime_seconds": time.perf_counter() - started,
            "protected_2024_opened": False,
            "selection_policy": "Sensitivity only; no automatic change to benchmark parameters",
        },
        output / "study_summary.json",
    )
    print(f"Completed parameter evidence in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/regional_parameter_study.yaml")
    )
    args = parser.parse_args()
    run(Path.cwd(), args.config.resolve())
