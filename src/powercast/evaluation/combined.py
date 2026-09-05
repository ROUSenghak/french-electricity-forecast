"""Expand the improved SARIMA and evaluate fixed SARIMA/Ridge switching rules."""

import argparse
import json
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
    SUM_COLUMNS,
    aggregate_metrics,
    classical_task,
    fit_origin_for_fold,
    metric_components,
)
from powercast.evaluation.visual_evidence import validate_predictions
from powercast.models.classical import (
    MEMORY_NO_FILTERED_COV,
    MEMORY_NO_FORECAST,
    MEMORY_NO_GAIN,
    MEMORY_NO_LIKELIHOOD,
    MEMORY_NO_PREDICTED_COV,
    MEMORY_NO_SMOOTHING,
    origin_forecasts,
)

IMPROVED = "sarima_200_100_24"
RIDGE = "regional_ridge_calendar_load"
ORIGINAL = "sarima_100_100_24"
HYBRID_ORIGINAL = "hybrid_original_h4"
HYBRID_IMPROVED = "hybrid_improved_h4"
LABELS = {
    RIDGE: "Regional Ridge",
    ORIGINAL: "Original SARIMA",
    IMPROVED: "Improved SARIMA",
    HYBRID_ORIGINAL: "Original SARIMA → Ridge",
    HYBRID_IMPROVED: "Improved SARIMA → Ridge",
}


def fixed_switch(frame, short_model, switch_after=4):
    """Select by horizon only; never use actual demand or model errors."""
    if switch_after != 4 or not frame.horizon_hours.between(1, 24).all():
        raise ValueError("This experiment fixes the switch after horizon 4 within 1..24")
    return np.where(frame.horizon_hours.le(switch_after), frame[short_model], frame[RIDGE])


def forecast_from_audit(series, fold, origins, specification, audit):
    """Reuse an audited fit with identical training normalization and causal filtering."""
    cutoff = fit_origin_for_fold(fold)
    if not audit["converged"] or pd.Timestamp(audit["fit_origin_ts_utc"]) != cutoff:
        raise ValueError("Cannot reuse a failed fit or a different fitting cutoff")
    if str(series.index.tz) != "UTC" or not series.index.equals(
        pd.date_range(series.index.min(), series.index.max(), freq="h")
    ):
        raise ValueError("Reuse requires a complete UTC-hour grid with explicit gaps")
    if origins.min() < cutoff:
        raise ValueError("Parameters are unavailable at an origin")
    training = series.loc[series.index < cutoff]
    if (
        pd.Timestamp(audit["latest_fit_label_ts_utc"]) != training.index.max()
        or audit["training_observed_hours"] != training.notna().sum()
        or audit["training_grid_hours"] != len(training)
    ):
        raise ValueError("Training labels differ from the audited fit")
    mean, scale = float(training.mean()), float(training.std())
    available = series.loc[series.index < origins.max()]
    model = SARIMAX(
        (available - mean) / scale,
        order=tuple(specification["order"]),
        seasonal_order=tuple(specification["seasonal_order"]),
        trend=specification["trend"],
        simple_differencing=False,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    memory = (
        MEMORY_NO_FILTERED_COV
        | MEMORY_NO_FORECAST
        | MEMORY_NO_GAIN
        | MEMORY_NO_LIKELIHOOD
        | MEMORY_NO_PREDICTED_COV
        | MEMORY_NO_SMOOTHING
    )
    result = model.filter(
        [audit["parameters"][name] for name in model.param_names], conserve_memory=memory
    )
    return origin_forecasts(result, available.index, origins, mean=mean, scale=scale)


def verify_identity(root, identity):
    for name, expected in identity.items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Changed source, predictions, or implementation: {name}")


def run(root, config_path, resume=False):
    started = time.perf_counter()
    config = yaml.safe_load(config_path.read_text())
    if config["status"] != "development_only" or config["improved_model"] != IMPROVED:
        raise ValueError("Only the specified development experiment is supported")
    if config["switch_after_horizon"] != 4:
        raise ValueError("The switching horizon is fixed at 4")
    baseline = root / config["baseline_directory"]
    study = root / config["parameter_study_directory"]
    output = root / config["output_directory"]
    old = json.loads((baseline / "experiment_summary.json").read_text())
    prior = json.loads((study / "study_summary.json").read_text())
    if not old["complete_comparison"] or old["scope"] != "full_development":
        raise ValueError("Requires the complete full-development benchmark")
    if old["protected_2024_opened"] or prior["protected_2024_opened"]:
        raise ValueError("Protected targets cannot enter this experiment")
    if config["specification"] != prior["config"]["classical_models"][IMPROVED]:
        raise ValueError("Improved specification differs from the fitted parameter study")
    folds = old["folds"]
    if folds != prior["folds"]:
        raise ValueError("Baseline and parameter study folds differ")
    for fold in folds:
        fit_origin_for_fold(fold)
    identity = {**old["source_sha256"], **prior["source_sha256"]}
    # Check both independently so overlapping names cannot conceal disagreement.
    verify_identity(root, old["source_sha256"])
    verify_identity(root, prior["source_sha256"])
    paths = [
        config_path,
        Path(__file__).resolve(),
        baseline / "experiment_summary.json",
        study / "study_summary.json",
        study / "fit_audit.json",
        root / "src/powercast/evaluation/visual_evidence.py",
        baseline / "metric_components.csv",
        baseline / "overall_metrics.csv",
        *sorted((baseline / "predictions").glob("*.parquet")),
        *sorted((study / "predictions").glob("*.parquet")),
    ]
    if len(list((baseline / "predictions").glob("*.parquet"))) != 72:
        raise ValueError("Expected all 72 baseline partitions")
    identity.update({str(p.relative_to(root)): sha256_file(p) for p in paths})
    if output.exists() and any(output.iterdir()):
        if not resume or (output / "experiment_summary.json").exists():
            raise FileExistsError("Use a fresh directory, or --resume for an incomplete run")
        manifest = json.loads((output / "run_identity.json").read_text())
        if manifest["source_sha256"] != identity:
            raise ValueError("Cannot resume after source/code/configuration changes")
    else:
        output.mkdir(parents=True, exist_ok=True)
        (output / "checkpoints").mkdir()
        (output / "predictions").mkdir()
        write_json_atomic(
            {"source_sha256": identity, "config": config}, output / "run_identity.json"
        )
    # First score the proposed existing-model hybrid without new fitting.
    original_parts = pd.read_csv(baseline / "metric_components.csv")
    original_parts = original_parts.loc[
        (original_parts.horizon_hours.le(4) & original_parts.model.eq(ORIGINAL))
        | (original_parts.horizon_hours.gt(4) & original_parts.model.eq(RIDGE))
    ].copy()
    original_parts["model"] = HYBRID_ORIGINAL
    existing_score = aggregate_metrics(original_parts, ["model"])
    existing_score.to_csv(output / "existing_hybrid_metrics.csv", index=False)
    print(
        "Existing-model hybrid:",
        existing_score[["wape_percent", "mae_mw"]].to_dict("records"),
        flush=True,
    )
    print("Loading verified regional development inputs", flush=True)
    frame, _, _ = load_regional_frame(root, root / config["source_config"])
    if sorted(frame.region_code.unique()) != sorted(old["regions"]):
        raise ValueError("Region scope differs from baseline")
    reuse = {
        (str(r["region_code"]).zfill(2), r["fold"]): r
        for r in json.loads((study / "fit_audit.json").read_text())
        if r["model"] == IMPROVED and r["converged"]
    }
    components, weekly, contexts, audits = [], [], [], []
    for fold in folds:
        start = pd.Timestamp(fold["validation_start_utc_inclusive"])
        end = pd.Timestamp(fold["validation_end_utc_exclusive"])
        origins = pd.date_range(start - pd.Timedelta(hours=24), end, freq="h", inclusive="left")
        forecasts, tasks = {}, []

        def checkpoint(region, values, audit, *, fold=fold, origins=origins, forecasts=forecasts):
            path = output / "checkpoints" / f"{fold['name']}_{region}.parquet"
            table = pd.DataFrame(values, columns=[f"h{h:02d}" for h in range(1, 25)])
            table.insert(0, "origin_ts_utc", origins)
            temporary = path.with_suffix(".tmp.parquet")
            table.to_parquet(temporary, index=False)
            temporary.replace(path)
            record = {
                **audit,
                "fold": fold["name"],
                "region_code": region,
                "model": IMPROVED,
                "checkpoint_sha256": sha256_file(path),
            }
            write_json_atomic(record, path.with_suffix(".json"))
            forecasts[region] = values
            audits.append(record)

        for region in old["regions"]:
            path = output / "checkpoints" / f"{fold['name']}_{region}.parquet"
            if path.exists() and path.with_suffix(".json").exists():
                record = json.loads(path.with_suffix(".json").read_text())
                if sha256_file(path) != record["checkpoint_sha256"]:
                    raise ValueError("Corrupt forecast checkpoint")
                cached = pd.read_parquet(path)
                if not pd.DatetimeIndex(cached.origin_ts_utc).equals(origins):
                    raise ValueError("Checkpoint origin grid differs")
                forecasts[region] = cached.drop(columns="origin_ts_utc").to_numpy()
                audits.append(record)
                continue
            series = (
                frame.loc[frame.region_code.eq(region)]
                .set_index("target_ts_utc")["target_load_mw"]
                .loc[pd.Timestamp(fold["train_start_utc_inclusive"]) :]
                .asfreq("h")
            )
            if (region, fold["name"]) in reuse:
                audit = reuse[region, fold["name"]]
                before = time.perf_counter()
                with threadpool_limits(limits=1):
                    values = forecast_from_audit(
                        series, fold, origins, config["specification"], audit
                    )
                max_difference = 0.0
                for horizon in prior["config"]["horizons"]:
                    previous = pd.read_parquet(
                        study / "predictions" / f"{fold['name']}_h{horizon:02d}.parquet"
                    )
                    previous = previous.loc[previous.region_code.eq(region)]
                    restored = values[origins.get_indexer(previous.origin_ts_utc), horizon - 1]
                    # Saved JSON coefficients have 10 decimal places; allow 0.001 MW rounding.
                    np.testing.assert_allclose(restored, previous[IMPROVED], rtol=0, atol=0.001)
                    max_difference = max(
                        max_difference,
                        float(np.max(np.abs(restored - previous[IMPROVED].to_numpy()))),
                    )
                checkpoint(
                    region,
                    values,
                    {
                        **audit,
                        "fit_reused": True,
                        "new_fit_seconds": 0.0,
                        "reuse_max_prediction_difference_mw": max_difference,
                        "new_filter_seconds": time.perf_counter() - before,
                    },
                )
                print(f"{fold['name']} region {region}: audited parameters reused", flush=True)
            else:
                tasks.append(
                    (
                        region,
                        IMPROVED,
                        series,
                        fold,
                        origins,
                        config["specification"],
                        config["maxiter"],
                    )
                )
        with ProcessPoolExecutor(
            max_workers=config["workers"], mp_context=multiprocessing.get_context("spawn")
        ) as executor:
            futures = [executor.submit(classical_task, task) for task in tasks]
            for future in as_completed(futures):
                region, _, values, audit = future.result()
                checkpoint(
                    region,
                    values,
                    {**audit, "fit_reused": False, "new_fit_seconds": audit.get("fit_seconds", 0)},
                )
                print(f"{fold['name']} region {region}: converged={audit['converged']}", flush=True)
        for horizon in range(1, 25):
            saved = pd.read_parquet(
                baseline / "predictions" / f"{fold['name']}_h{horizon:02d}.parquet"
            )
            validate_predictions(saved)
            values = np.full(len(saved), np.nan)
            for region, matrix in forecasts.items():
                mask = saved.region_code.eq(region).to_numpy()
                positions = origins.get_indexer(saved.loc[mask, "origin_ts_utc"])
                if (positions < 0).any():
                    raise ValueError("Unmatched forecast origin")
                values[mask] = matrix[positions, horizon - 1]
            saved[IMPROVED] = values
            saved[HYBRID_ORIGINAL] = fixed_switch(saved, ORIGINAL)
            saved[HYBRID_IMPROVED] = fixed_switch(saved, IMPROVED)
            saved.to_parquet(
                output / "predictions" / f"{fold['name']}_h{horizon:02d}.parquet", index=False
            )
            local = saved.target_ts_utc.dt.tz_convert("Europe/Paris")
            saved["target_local_hour"] = local.dt.hour
            saved["season"] = local.dt.month.map(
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
            day = saved.target_ts_utc.dt.floor("D")
            saved["week_start"] = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
            saved["horizon_band"] = np.where(saved.horizon_hours.le(4), "1–4h", "5–24h")
            for model in LABELS:
                saved["model"] = model
                components.append(
                    metric_components(
                        saved,
                        saved[model],
                        ["model", "fold", "region_code", "horizon_hours"],
                        saved.common_eligible,
                    )
                )
                weekly.append(
                    metric_components(
                        saved,
                        saved[model],
                        ["model", "fold", "week_start", "horizon_band"],
                        saved.common_eligible,
                    )
                )
                contexts.append(
                    metric_components(
                        saved,
                        saved[model],
                        ["model", "season", "target_local_hour"],
                        saved.common_eligible,
                    )
                )
        print(f"{fold['name']}: 24 partitions scored", flush=True)
    table = pd.concat(components, ignore_index=True)
    table.to_csv(output / "metric_components.csv", index=False)
    for name, groups in {
        "overall_metrics": ["model"],
        "metrics_by_fold": ["model", "fold"],
        "metrics_by_horizon": ["model", "horizon_hours"],
        "metrics_by_region": ["model", "region_code"],
        "metrics_by_region_horizon": ["model", "region_code", "horizon_hours"],
    }.items():
        aggregate_metrics(table, groups).to_csv(output / f"{name}.csv", index=False)
    for column in ["season", "target_local_hour"]:
        aggregate_metrics(pd.concat(contexts), ["model", column]).to_csv(
            output / f"metrics_by_{column}.csv", index=False
        )
    aggregate_metrics(pd.concat(weekly), ["model", "fold", "week_start", "horizon_band"]).to_csv(
        output / "weekly_metrics.csv", index=False
    )
    pd.DataFrame(audits).to_json(output / "fit_audit.json", orient="records", indent=2)
    overall = aggregate_metrics(table, ["model"])
    # Independently scored stitched forecasts must match the source-component calculation.
    np.testing.assert_allclose(
        overall.set_index("model").loc[HYBRID_ORIGINAL, SUM_COLUMNS].to_numpy(dtype=float),
        existing_score.iloc[0][SUM_COLUMNS].to_numpy(dtype=float),
        rtol=1e-10,
    )
    verify_identity(root, identity)
    write_json_atomic(
        {
            "scope": "full_development_combined",
            "config": config,
            "source_sha256": identity,
            "regions": old["regions"],
            "folds": folds,
            "protected_2024_opened": False,
            "models": list(LABELS),
            "complete_comparison": bool(overall.comparison_complete.all()),
            "failed_fits": sum(not a["converged"] for a in audits),
            "reused_fits": sum(a["fit_reused"] for a in audits),
            "runtime_this_invocation_seconds": time.perf_counter() - started,
            "selection_caveat": (
                "Orders and switch chosen on development data; no untouched test claim"
            ),
            "overall_metrics": json.loads(overall.to_json(orient="records")),
        },
        output / "experiment_summary.json",
    )
    print(
        overall[["model", "wape_percent", "forecast_coverage"]].to_string(index=False), flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/regional_combined_forecast.yaml")
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(Path.cwd(), args.config.resolve(), args.resume)


if __name__ == "__main__":
    main()
