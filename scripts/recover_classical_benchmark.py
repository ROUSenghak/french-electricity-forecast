"""Retry failed classical fits and reconcile reports, preserving the initial run.

The normal benchmark now retries failed L-BFGS fits with Powell automatically.
This recovery command reuses successful predictions from an earlier completed run;
it changes only failed model/region/fold partitions and records their provenance.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.regional import load_regional_frame
from powercast.evaluation.regional import (
    SUM_COLUMNS,
    aggregate_metrics,
    fit_origin_for_fold,
    metric_components,
)
from powercast.models.classical import fit_and_forecast


def recover(initial: Path, output: Path):
    started = time.perf_counter()
    root = Path.cwd()
    summary_path = initial / "experiment_summary.json"
    summary = json.loads(summary_path.read_text())
    config = summary["specification"]
    if summary["scope"] != "full_development" or summary["protected_2024_opened"]:
        raise ValueError("Recovery requires a completed development-only run")
    # Only the documented optimizer implementation may differ from the original run.
    for name, expected in summary["source_sha256"].items():
        if name != "src/powercast/models/classical.py" and sha256_file(root / name) != expected:
            raise ValueError(f"Changed input or implementation: {name}")
    audits = json.loads((initial / "fit_audit.json").read_text())
    failures = [record for record in audits if not record["converged"]]
    if not failures:
        raise ValueError("There are no failed fits to recover")
    if output.exists():
        raise FileExistsError(output)
    frame, _, _ = load_regional_frame(root, root / config["experiment"]["source_config"])
    shutil.copytree(initial, output)
    # Do not expose an old completion marker while replacing failed predictions.
    (output / "experiment_summary.json").unlink()
    components = pd.read_csv(output / "metric_components.csv", dtype={"region_code": str})
    context_additions = {c: [] for c in ["season", "target_local_hour", "target_is_public_holiday"]}
    recovery_records = []
    for failed in failures:
        region, model = failed["region_code"], failed["model"]
        fold = next(f for f in summary["folds"] if f["name"] == failed["fold"])
        start = pd.Timestamp(fold["validation_start_utc_inclusive"])
        end = pd.Timestamp(fold["validation_end_utc_exclusive"])
        origins = pd.date_range(start - pd.Timedelta(hours=24), end, freq="h", inclusive="left")
        series = frame.loc[frame.region_code.eq(region)].set_index("target_ts_utc").target_load_mw
        series = series.loc[series.index >= pd.Timestamp(fold["train_start_utc_inclusive"])].asfreq(
            "h"
        )
        print(f"Retrying {model}, region {region}, {fold['name']}", flush=True)
        predictions, audit = fit_and_forecast(
            series,
            fit_origin=fit_origin_for_fold(fold),
            origins=origins,
            specification=config["classical_models"][model],
            maxiter=config["classical_models"]["maxiter"],
        )
        if predictions is None:
            raise RuntimeError(f"Recovery did not converge: {audit}")
        for horizon in range(1, 25):
            path = output / "predictions" / f"{fold['name']}_h{horizon:02d}.parquet"
            saved = pd.read_parquet(path)
            rows = saved.region_code.eq(region)
            # Failed fits must not already have partially scored predictions.
            if saved.loc[rows, model].notna().any():
                raise ValueError("Recovery only replaces entirely failed region/model fits")
            positions = origins.get_indexer(saved.loc[rows, "origin_ts_utc"])
            saved.loc[rows, model] = predictions[positions, horizon - 1]
            saved.to_parquet(path, index=False)
            evaluation = saved.loc[rows].copy()
            evaluation["model"] = model
            local = evaluation.target_ts_utc.dt.tz_convert("Europe/Paris")
            evaluation["target_local_hour"] = local.dt.hour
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
            holiday_map = (
                frame.loc[frame.region_code.eq(region)]
                .set_index("target_ts_utc")
                .target_is_public_holiday
            )
            evaluation["target_is_public_holiday"] = evaluation.target_ts_utc.map(holiday_map)
            values = evaluation[model].to_numpy()
            replacement = metric_components(
                evaluation,
                values,
                ["model", "fold", "region_code", "horizon_hours"],
                evaluation.common_eligible,
            )
            mask = (
                components.model.eq(model)
                & components.fold.eq(fold["name"])
                & components.region_code.eq(region)
                & components.horizon_hours.eq(horizon)
            )
            assert mask.sum() == 1
            assert components.loc[mask, "observations"].eq(0).all()
            assert components.loc[mask, "expected"].iloc[0] == replacement.expected.iloc[0]
            components.loc[mask, SUM_COLUMNS] = replacement[SUM_COLUMNS].to_numpy()
            for column in context_additions:
                addition = metric_components(
                    evaluation, values, ["model", column], evaluation.common_eligible
                )
                # The original aggregate already counted the expected rows.
                addition["expected"] = 0
                context_additions[column].append(addition)
        failed.update(audit)
        recovery_records.append(
            {
                "region_code": region,
                "model": model,
                "fold": fold["name"],
                "optimizer_attempts": audit["optimizer_attempts"],
            }
        )
    components.to_csv(output / "metric_components.csv", index=False)
    for name, groups in {
        "overall_metrics": ["model"],
        "metrics_by_fold": ["model", "fold"],
        "metrics_by_horizon": ["model", "horizon_hours"],
        "metrics_by_region": ["model", "region_code"],
        "metrics_by_region_horizon": ["model", "region_code", "horizon_hours"],
    }.items():
        aggregate_metrics(components, groups).to_csv(output / f"{name}.csv", index=False)
    for column, additions in context_additions.items():
        path = output / f"metrics_by_{column}.csv"
        old = pd.read_csv(path)[["model", column, *SUM_COLUMNS]]
        aggregate_metrics(pd.concat([old, *additions]), ["model", column]).to_csv(path, index=False)
    regional = aggregate_metrics(components, ["model", "region_code"])
    overall = aggregate_metrics(components, ["model"]).merge(
        regional.groupby("model").wape_percent.mean().rename("macro_region_wape_percent"),
        on="model",
    )
    overall.to_csv(output / "overall_metrics.csv", index=False)
    coverage_path = output / "coverage.csv"
    coverage = pd.read_csv(coverage_path)
    for recovered in recovery_records:
        for horizon in range(1, 25):
            saved = pd.read_parquet(
                output / "predictions" / f"{recovered['fold']}_h{horizon:02d}.parquet"
            )
            model = recovered["model"]
            rows = (
                coverage.model.eq(model)
                & coverage.fold.eq(recovered["fold"])
                & coverage.horizon_hours.eq(horizon)
            )
            coverage.loc[rows, "forecasts_on_observed_targets"] = int(
                (saved.target_load_mw.notna() & np.isfinite(saved[model])).sum()
            )
            coverage.loc[rows, "forecasts_on_common_rows"] = int(
                (saved.common_eligible & np.isfinite(saved[model])).sum()
            )
    coverage.to_csv(coverage_path, index=False)
    pd.DataFrame(audits).to_json(output / "fit_audit.json", orient="records", indent=2)
    summary["recovery"] = {
        "initial_run": str(initial.relative_to(root)),
        "initial_summary_sha256": sha256_file(summary_path),
        "refitted": recovery_records,
        "policy": "Reuse successful predictions; retry failures on the same data and model order.",
    }
    for name in ["src/powercast/models/classical.py", "scripts/recover_classical_benchmark.py"]:
        summary["source_sha256"][name] = sha256_file(root / name)
    summary["runtime_seconds"] += time.perf_counter() - started
    summary["complete_comparison"] = bool(overall.comparison_complete.all())
    summary["failed_classical_fits"] = sum(not a["converged"] for a in audits)
    summary["overall_metrics"] = json.loads(overall.to_json(orient="records"))
    write_json_atomic(summary, output / "experiment_summary.json")
    print(overall[["model", "wape_percent", "forecast_coverage"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        recover(args.initial.resolve(), args.output.resolve())
