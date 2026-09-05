"""Controlled regional Ridge weather ablation on identical training and evaluation rows."""

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.regional import load_regional_frame
from powercast.evaluation.combined import verify_identity
from powercast.evaluation.regional import aggregate_metrics, metric_components
from powercast.features.regional import ALL_OPERATIONAL_FEATURES, build_horizon_frame
from powercast.models.regional_ridge import fit_horizon

REFERENCE = "regional_ridge_calendar_load"
CONTROL = "regional_ridge_matched_training"
WEATHER = "regional_ridge_matched_training_weather"
LABELS = {
    REFERENCE: "Existing regional Ridge",
    CONTROL: "Ridge — matched training",
    WEATHER: "Ridge + weather — matched training",
}


def run(root, config_path):
    started = time.perf_counter()
    config = yaml.safe_load(config_path.read_text())
    if (
        config["status"] != "development_only"
        or config["alpha"] != 100
        or config["common_training"] is not True
        or config["weather_availability_hours"] != 48
    ):
        raise ValueError(
            "This comparison fixes alpha 100, matched training and 48h delayed weather"
        )
    baseline = root / config["baseline_directory"]
    output = root / config["output_directory"]
    if output.exists():
        raise FileExistsError("Choose a fresh experiment output directory")
    prior = json.loads((baseline / "experiment_summary.json").read_text())
    if prior["scope"] != "full_development" or not prior["complete_comparison"]:
        raise ValueError("Requires the complete full-development benchmark")
    if prior["protected_2024_opened"]:
        raise ValueError("Protected targets cannot enter this experiment")
    paths = [
        config_path,
        Path(__file__),
        root / "src/powercast/models/regional_ridge.py",
        baseline / "experiment_summary.json",
        *sorted((baseline / "predictions").glob("*.parquet")),
    ]
    if len(list((baseline / "predictions").glob("*.parquet"))) != 72:
        raise ValueError("Expected all 72 baseline partitions")
    identity = dict(prior["source_sha256"])
    verify_identity(root, identity)
    identity.update({str(p.resolve().relative_to(root)): sha256_file(p) for p in paths})
    output.mkdir(parents=True)
    (output / "predictions").mkdir()
    write_json_atomic({"config": config, "source_sha256": identity}, output / "run_identity.json")
    # Keep source handles open through the run on cloud-managed local workspaces.
    with ExitStack() as stack:
        for name in identity:
            stack.enter_context((root / name).open("rb"))
        frame, _, sources = load_regional_frame(root, root / config["source_config"])
        if any(identity.get(name) != digest for name, digest in sources.items()):
            raise ValueError("Loaded inputs differ from the original benchmark")
        source_config = yaml.safe_load((root / config["source_config"]).read_text())
        if source_config["validation"]["folds"] != prior["folds"]:
            raise ValueError("Development folds differ")
        components, weekly, audits = [], [], []
        for horizon in range(1, 25):
            horizon_frame = build_horizon_frame(frame, horizon)
            for fold in prior["folds"]:
                filename = f"{fold['name']}_h{horizon:02d}.parquet"
                saved = pd.read_parquet(baseline / "predictions" / filename)
                keys = ["region_code", "origin_ts_utc", "target_ts_utc", "horizon_hours"]
                indexed = horizon_frame.set_index(keys)
                aligned = indexed.reindex(pd.MultiIndex.from_frame(saved[keys])).reset_index()
                np.testing.assert_allclose(
                    aligned.target_load_mw, saved.target_load_mw, equal_nan=True
                )
                if (
                    not np.isfinite(
                        aligned.loc[
                            saved.common_eligible,
                            [c for c in ALL_OPERATIONAL_FEATURES if c != "region_code"],
                        ]
                    )
                    .all()
                    .all()
                ):
                    raise ValueError("Original common cohort has unavailable predictors")
                saved[CONTROL], saved[WEATHER] = np.nan, np.nan
                for region in prior["regions"]:
                    training_frame = horizon_frame.loc[horizon_frame.region_code.eq(region)]
                    mask = saved.region_code.eq(region) & saved.common_eligible
                    pair = []
                    for name, weather in ((CONTROL, False), (WEATHER, True)):
                        model, audit = fit_horizon(
                            training_frame,
                            fold,
                            region,
                            weather=weather,
                            common_training=True,
                            alpha=config["alpha"],
                        )
                        with threadpool_limits(limits=1):
                            saved.loc[mask, name] = model.predict(
                                aligned.loc[mask, model.feature_names_in_]
                            )
                        audits.append({**audit, "model": name})
                        pair.append(audit["training_observed_hours"])
                    if pair[0] != pair[1]:
                        raise ValueError("Training cohort differs between candidates")
                if not np.isfinite(saved.loc[saved.common_eligible, list(LABELS)]).all().all():
                    raise ValueError("A candidate is missing a common-eligible forecast")
                saved.to_parquet(output / "predictions" / filename, index=False)
                day = saved.target_ts_utc.dt.floor("D")
                saved["week_start"] = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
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
                            ["model", "fold", "week_start"],
                            saved.common_eligible,
                        )
                    )
            print(
                f"Horizon {horizon:02d}: all three years and 12 regional pairs scored", flush=True
            )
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
        aggregate_metrics(pd.concat(weekly), ["model", "fold", "week_start"]).to_csv(
            output / "weekly_metrics.csv", index=False
        )
        pd.DataFrame(audits).to_csv(output / "fit_audit.csv", index=False)
        verify_identity(root, identity)
        overall = aggregate_metrics(table, ["model"])
        write_json_atomic(
            {
                "scope": "full_development_regional_weather",
                "complete_comparison": True,
                "protected_2024_opened": False,
                "config": config,
                "regions": prior["regions"],
                "folds": prior["folds"],
                "source_sha256": identity,
                "fits": len(audits),
                "models": LABELS,
                "runtime_seconds": time.perf_counter() - started,
                "interpretation": (
                    "Weather ablation uses matched training and scoring rows; no retuning"
                ),
            },
            output / "experiment_summary.json",
        )
        print(
            overall[["model", "wape_percent", "mae_mw", "forecast_coverage"]].to_string(index=False)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/regional_weather_comparison.yaml")
    )
    args = parser.parse_args()
    run(Path.cwd(), args.config.resolve())


if __name__ == "__main__":
    main()
