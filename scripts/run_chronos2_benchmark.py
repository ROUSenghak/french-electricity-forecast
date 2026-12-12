"""Zero-shot Chronos-2 against the active LightGBM release on data after its fit cutoff.

uv run --with chronos-forecasting==3.0.0 --with torch==2.15.0 --with transformers==5.27.1 \
    python scripts/run_chronos2_benchmark.py

Both models are scored on the same v2 cohort: hourly origins, horizons 1..24, demand available
through origin minus two hours, equal-mean regional WAPE. Nothing is retrained or tuned.
Raw downloads, predictions and the summary are written to artifacts/chronos2/.
"""

import argparse
import importlib.metadata
import io
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

from powercast.data.manifest import write_json_atomic
from powercast.models import chronos2
from powercast.v2.data import aggregate_raw, attach_calendar
from powercast.v2.evidence import predict_package
from powercast.v2.metrics import (
    add_intervals,
    grouped_scores,
    interval_scores,
    paired_bootstrap,
    point_scores,
    primary_score,
)
from powercast.v2.registry import active_release
from powercast.v2.runtime import runtime_path
from powercast.v2.sources import ODRE, archive_download, calendar_asof

OUTPUT = Path("artifacts/chronos2")
KEYS = ["region_code", "origin_ts_utc", "horizon_hours"]
CONTEXT_HOURS = 720  # Fixed in the original Colab experiment; not tuned on this window.
CHECKPOINT = {"model": "amazon/chronos-2", "revision": "29ec3766d36d6f73f0696f85560a422f50e8498c"}
VERSIONS = ["chronos-forecasting", "torch", "transformers", "lightgbm", "numpy", "pandas"]


def download(start, end):
    """Consolidated hours where published, otherwise RTE real-time (provisional) hours."""
    pieces = []
    for dataset, cadence in [("eco2mix-regional-cons-def", 30), ("eco2mix-regional-tr", 15)]:
        where = f"date_heure >= date'{start.isoformat()}' AND date_heure < date'{end.isoformat()}'"
        path, metadata = archive_download(
            ODRE + dataset + "/exports/json",
            params={
                "where": where,
                "select": "code_insee_region,date_heure,date,heure,consommation,nature",
                "timezone": "UTC",
            },
            root=OUTPUT,
            kind=dataset,
        )
        raw = pd.read_json(io.StringIO(path.read_text()), dtype={"code_insee_region": str})
        hourly, audit = aggregate_raw(
            raw,
            start=start,
            end=end,
            cadence_minutes=cadence,
            retrieved_at=metadata["retrieved_at"],
        )
        print(dataset, audit, flush=True)
        pieces.append(hourly.set_index(["region_code", "target_ts_utc"]))
    hourly, provisional = pieces
    fill = hourly.target_load_mw.isna()
    hourly.loc[fill] = provisional.loc[fill]
    return hourly.reset_index()


def forecast_chronos(origins, device):
    import torch
    from chronos import Chronos2Pipeline

    hourly = pd.read_parquet(OUTPUT / "hourly.parquet")
    pipeline = Chronos2Pipeline.from_pretrained(
        CHECKPOINT["model"], revision=CHECKPOINT["revision"], device_map=device
    )
    pieces = []
    for i in range(0, len(origins), 240):  # Chunks report progress and bound MPS memory.
        pieces.append(
            chronos2.forecast(pipeline, hourly, origins[i : i + 240], context_hours=CONTEXT_HOURS)
        )
        if device == "mps":
            torch.mps.empty_cache()
        print(f"chronos2 origins {min(i + 240, len(origins))}/{len(origins)}", flush=True)
    pd.concat(pieces, ignore_index=True).to_parquet(OUTPUT / "chronos2.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2026-09-11T00:00Z", help="First origin (UTC)")
    parser.add_argument("--end", help="Data end, exclusive (default: today 00:00 UTC)")
    parser.add_argument("--device", default="mps", help="Torch device: mps, cuda or cpu")
    parser.add_argument("--chronos", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args()

    root = runtime_path()
    directory, manifest = active_release(root)  # Verifies release checksums and versions.
    start = pd.Timestamp(arguments.start)
    end = pd.Timestamp(arguments.end or pd.Timestamp.now(tz="UTC").floor("D"))
    if start <= pd.Timestamp(manifest["fit_cutoff"]):
        raise ValueError("Origins must follow the release fit cutoff to stay out of sample")
    origins = pd.date_range(start, end - pd.Timedelta(hours=25), freq="h")
    first_hour = start - pd.Timedelta(hours=CONTEXT_HOURS + chronos2.AVAILABILITY_HOURS)

    if arguments.chronos:
        return forecast_chronos(origins, arguments.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    hourly = download(first_hour, end)
    statuses = hourly.source_status.value_counts().to_dict()
    hourly = attach_calendar(
        hourly[["region_code", "target_ts_utc", "target_load_mw"]],
        calendar_asof(root, pd.Timestamp.now(tz="UTC")),
    )
    hourly.to_parquet(OUTPUT / "hourly.parquet", index=False)

    # torch and LightGBM bundle different libomp runtimes that crash in one process.
    window = ["--start", start.isoformat(), "--end", end.isoformat(), "--device", arguments.device]
    subprocess.run([sys.executable, __file__, "--chronos", *window], check=True)
    chronos = pd.read_parquet(OUTPUT / "chronos2.parquet")

    package = joblib.load(directory / "models.joblib")
    rows = predict_package(package, hourly)
    rows = rows.loc[rows.origin_ts_utc.isin(origins)].reset_index(drop=True)
    seed = pd.read_parquet(directory / "calibration.parquet")
    rows = add_intervals(rows, seed).rename(
        columns={
            "prediction_mw": "lightgbm",
            "lower_mw": "lightgbm_lower",
            "upper_mw": "lightgbm_upper",
        }
    )
    naive = predict_package({"specification": {"family": "weekly_naive"}}, hourly)
    rows = rows.merge(
        naive[[*KEYS, "prediction_mw"]].rename(columns={"prediction_mw": "weekly_naive"}),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    rows = rows.merge(
        chronos.rename(
            columns={
                "prediction_mw": "chronos2",
                "lower_mw": "chronos2_lower",
                "upper_mw": "chronos2_upper",
            }
        ),
        on=[*KEYS, "target_ts_utc"],
        how="left",
        validate="one_to_one",
    )
    rows.to_parquet(OUTPUT / "predictions.parquet", index=False)

    # One cohort for every model: inputs the release requires, actual observed.
    cohort = rows.loc[rows.input_eligible].copy()
    models = ["weekly_naive", "lightgbm", "chronos2"]
    summary = {
        "release_id": manifest["release_id"],
        "fit_cutoff": manifest["fit_cutoff"],
        "origins": [origins.min().isoformat(), origins.max().isoformat(), len(origins)],
        "context_hours": CONTEXT_HOURS,
        "checkpoint": CHECKPOINT,
        "versions": {name: importlib.metadata.version(name) for name in VERSIONS},
        "hour_source_status": statuses,
        "models": {
            name: {
                **point_scores(cohort, name),
                "equal_region_wape_percent": primary_score(cohort, name),
            }
            for name in models
        },
        "intervals": {
            name: interval_scores(
                cohort.assign(lower_mw=cohort[f"{name}_lower"], upper_mw=cohort[f"{name}_upper"])
            )
            for name in ["lightgbm", "chronos2"]
        },
        "paired_chronos2_minus_lightgbm": paired_bootstrap(cohort, "chronos2", "lightgbm"),
    }
    regional = pd.DataFrame(
        {
            m: grouped_scores(cohort, ["region_code"], m).set_index("region_code").wape_percent
            for m in models
        }
    )
    by_horizon = pd.DataFrame(
        {
            m: grouped_scores(cohort, ["horizon_hours"], m).set_index("horizon_hours").wape_percent
            for m in models
        }
    )
    summary["regional_wape_percent"] = regional.round(3).to_dict()
    summary["horizon_wape_percent"] = by_horizon.round(3).to_dict()
    write_json_atomic(summary, OUTPUT / "summary.json")
    print(
        json.dumps(
            {k: summary[k] for k in ["models", "intervals", "paired_chronos2_minus_lightgbm"]},
            indent=2,
        )
    )
    print(regional.round(3).to_string())
    print(by_horizon.round(3).iloc[[0, 3, 5, 11, 17, 23]].to_string())


if __name__ == "__main__":
    main()
