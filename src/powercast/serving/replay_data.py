"""Prepare a compact, immutable control-tower dataset from verified regional inputs."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.regional import load_regional_frame
from powercast.features.regional import CALENDAR_FEATURES
from powercast.serving.regional_ridge import END, load_bundle


def validate_frame(frame, region):
    columns = ["region_code", "target_ts_utc", "target_load_mw", *CALENDAR_FEATURES]
    if not set(columns).issubset(frame.columns) or frame.empty:
        raise ValueError("Replay data is empty or missing required columns")
    times = pd.DatetimeIndex(frame.target_ts_utc)
    if str(times.tz) != "UTC" or not times.equals(
        pd.date_range(times.min(), times.max(), freq="h")
    ):
        raise ValueError("Replay data must preserve the complete unique hourly UTC grid")
    if not frame.region_code.eq(region).all() or times.max() >= END:
        raise ValueError("Replay region mismatch or protected targets present")
    if not np.isfinite(frame[CALENDAR_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Calendar inputs must be finite")
    observed = frame.target_load_mw.dropna().to_numpy(dtype=float)
    if not np.isfinite(observed).all():
        raise ValueError("Observed demand must be finite; missing values remain null")


def available_origins(frame, manifest):
    """Require every historical hour; missing future actuals do not block a forecast."""
    times = frame.target_ts_utc
    history_ready = frame.target_load_mw.notna().rolling(168).sum().shift(1).eq(168)
    start = max(
        pd.Timestamp(manifest["fit_origin_ts_utc"]),
        pd.Timestamp(manifest["fold"]["validation_start_utc_inclusive"]),
    )
    end = min(pd.Timestamp(manifest["fold"]["validation_end_utc_exclusive"]), END)
    mask = history_ready & times.ge(start) & (times + pd.Timedelta(hours=24)).lt(end)
    mask &= times.add(pd.Timedelta(hours=24)).le(times.max())
    return times.loc[mask].tolist()


def prepare(root, bundle, output):
    if output.exists():
        raise FileExistsError("Choose a new replay directory; snapshots are immutable")
    _, manifest = load_bundle(bundle)
    frame, _, sources = load_regional_frame(
        root, root / "configs/regional_forecast_experiment.yaml"
    )
    for name, expected in manifest["source_sha256"].items():
        if name in sources and sources[name] != expected:
            raise ValueError(f"Replay source differs from the trained bundle: {name}")
    start = pd.Timestamp(manifest["fold"]["validation_start_utc_inclusive"])
    end = pd.Timestamp(manifest["fold"]["validation_end_utc_exclusive"])
    frame = frame.loc[
        frame.region_code.eq(manifest["region_code"])
        & frame.target_ts_utc.ge(start - pd.Timedelta(hours=168))
        & frame.target_ts_utc.lt(end),
        ["region_code", "region_name", "target_ts_utc", "target_load_mw", *CALENDAR_FEATURES],
    ].reset_index(drop=True)
    validate_frame(frame, manifest["region_code"])
    origins = available_origins(frame, manifest)
    if not origins:
        raise ValueError("No usable origins in this replay snapshot")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        frame.to_parquet(staging / "hourly.parquet", index=False)
        metadata = {
            "format_version": 1,
            "mode": "historical_development_replay",
            "region_code": manifest["region_code"],
            "region_name": str(frame.region_name.iloc[0]),
            "bundle_id": sha256_file(bundle / "manifest.json"),
            "source_sha256": sources,
            "hourly_sha256": sha256_file(staging / "hourly.parquet"),
            "prepared_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "first_origin_utc": origins[0].isoformat(),
            "last_origin_utc": origins[-1].isoformat(),
            "origin_count": len(origins),
            "observation_vintage": "Historical definitive proxy; not live publication vintages",
        }
        write_json_atomic(metadata, staging / "manifest.json")
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, default=Path("artifacts/regional_ridge/ile_de_france_2023")
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/control_tower/replay"))
    args = parser.parse_args()
    print(json.dumps(prepare(Path.cwd(), args.bundle, args.output), indent=2))


if __name__ == "__main__":
    main()
