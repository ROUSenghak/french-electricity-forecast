"""Prepare and read bounded, immutable views of the existing 2023 benchmark.

Run preparation with the dev dependencies installed:
python -m powercast.serving.experiment_data
No fitting, source downloads, or protected 2024 consumption reads occur here.
"""

import argparse
import json
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file
from powercast.serving.regional_ridge import utc_origin

MODELS = {
    "regional_ridge_calendar_load": "Regional Ridge · demand + calendar",
    "ridge_calendar_load": "Pooled Ridge · demand + calendar",
    "ridge_calendar_load_weather": "Pooled Ridge · demand + calendar + lagged weather",
    "weekly_naive": "Weekly naïve · same hour last week",
    "arima_210": "ARIMA (2,1,0)",
    "sarima_100_100_24": "SARIMA (1,0,0) × (1,0,0,24)",
}
REGIONS = {
    "11": "Île-de-France",
    "24": "Centre-Val de Loire",
    "27": "Bourgogne-Franche-Comté",
    "28": "Normandie",
    "32": "Hauts-de-France",
    "44": "Grand Est",
    "52": "Pays de la Loire",
    "53": "Bretagne",
    "75": "Nouvelle-Aquitaine",
    "76": "Occitanie",
    "84": "Auvergne-Rhône-Alpes",
    "93": "Provence-Alpes-Côte d’Azur",
}
COLUMNS = [
    "region_code",
    "origin_ts_utc",
    "target_ts_utc",
    "horizon_hours",
    "target_load_mw",
    "common_eligible",
    *MODELS,
]
DEFAULT_OUTPUT = Path("artifacts/control_tower/experiments")


def validate_rows(frame):
    """Reject broken grids, timing, missing eligible values and nonfinite numbers."""
    if frame.empty or not set(COLUMNS).issubset(frame):
        raise ValueError("Empty or incomplete experiment data")
    keys = ["origin_ts_utc", "region_code", "horizon_hours"]
    if frame.duplicated(keys).any() or set(frame.region_code) != set(REGIONS):
        raise ValueError("Experiment region grid or duplicate keys invalid")
    origins, targets = frame.origin_ts_utc, frame.target_ts_utc
    if (
        str(origins.dtype) != "datetime64[ns, UTC]"
        or str(targets.dtype) != "datetime64[ns, UTC]"
        or origins.isna().any()
        or targets.isna().any()
        or not origins.eq(origins.dt.floor("h")).all()
        or not origins.ge(pd.Timestamp("2023-01-01", tz="UTC")).all()
        or not targets.lt(pd.Timestamp("2024-01-01", tz="UTC")).all()
        or not frame.horizon_hours.isin(range(1, 25)).all()
        or not targets.eq(origins + pd.to_timedelta(frame.horizon_hours, unit="h")).all()
    ):
        raise ValueError("Experiment timestamps or horizons invalid")
    if not frame.groupby("origin_ts_utc").size().eq(len(REGIONS) * 24).all():
        raise ValueError("Each origin must contain 12 regions × 24 horizons")
    values = frame[["target_load_mw", *MODELS]].to_numpy(dtype=float)
    if np.isinf(values).any() or (frame.target_load_mw.dropna() < 0).any():
        raise ValueError("Invalid experiment measurements")
    if frame.common_eligible.dtype != bool:
        raise ValueError("Eligibility must be boolean")
    if not np.isfinite(values[frame.common_eligible]).all():
        raise ValueError("Common eligible rows must have actuals and all model forecasts")


def prepare_map(source):
    # Preparation-only dependencies already provided by the project's geo dev stack.
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform

    project = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True).transform
    features = json.loads(source.read_text())["features"]
    codes = [f["properties"]["insee_reg"] for f in features]
    if len(codes) != len(set(codes)) or not (set(REGIONS) | {"94"}).issubset(codes):
        raise ValueError("Geography has missing or duplicate region codes")
    regions = []
    for feature in features:
        code = feature["properties"]["insee_reg"]
        if code not in REGIONS and code != "94":
            continue
        geometry = transform(project, shape(feature["geometry"]))
        if geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Invalid geometry for {code}")
        center = max(geometry.geoms, key=lambda p: p.area).representative_point()
        simplified = geometry.simplify(500, preserve_topology=True)
        polygons = [simplified] if simplified.geom_type == "Polygon" else simplified.geoms
        regions.append(
            {
                "code": code,
                "name": feature["properties"]["nom"],
                "center": [center.x / 1000, center.y / 1000],
                "polygons": [
                    [[round(x / 1000, 2), round(y / 1000, 2)] for x, y in p.exterior.coords]
                    for p in polygons
                    if p.area > 250_000
                ],
            }
        )
    return {
        "regions": regions,
        "projection": "EPSG:2154 (Lambert-93), kilometres",
        "simplification_metres": 500,
        "excluded_overseas_codes": ["01", "02", "03", "04", "06"],
    }


def prepare(benchmark, geography, output):
    if output.exists():
        raise FileExistsError(f"Snapshot already exists: {output}; use a new output directory")
    summary_path = benchmark / "experiment_summary.json"
    summary = json.loads(summary_path.read_text())
    if (
        not summary["complete_comparison"]
        or summary["failed_classical_fits"]
        or summary["scope"] != "full_development"
        or set(summary["models"]) != set(MODELS)
    ):
        raise ValueError("Expected the completed six-model development benchmark")
    metadata_path = geography.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text())
    if sha256_file(geography) != metadata["sha256"] or metadata["crs"] != "EPSG:4326":
        raise ValueError("Geography checksum or CRS mismatch")
    map_data = prepare_map(geography)
    sources = {
        str(summary_path): sha256_file(summary_path),
        str(geography): sha256_file(geography),
        str(metadata_path): sha256_file(metadata_path),
    }
    frames = []
    for horizon in range(1, 25):
        path = benchmark / "predictions" / f"validation_2023_h{horizon:02}.parquet"
        sources[str(path)] = sha256_file(path)
        frame = pd.read_parquet(path, columns=COLUMNS)
        if not frame.horizon_hours.eq(horizon).all():
            raise ValueError(f"Wrong horizon in {path}")
        frames.append(
            frame.loc[
                frame.origin_ts_utc.ge(pd.Timestamp("2023-01-01", tz="UTC"))
                & frame.origin_ts_utc.lt(pd.Timestamp("2023-12-31", tz="UTC"))
            ]
        )
    frame = pd.concat(frames, ignore_index=True).sort_values(
        ["origin_ts_utc", "region_code", "horizon_hours"]
    )
    validate_rows(frame)
    expected_origins = pd.date_range("2023-01-01", "2023-12-30T23:00", freq="h", tz="UTC")
    if not pd.DatetimeIndex(frame.origin_ts_utc.unique()).equals(expected_origins):
        raise ValueError("Incomplete 2023 origin catalogue")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        staged = Path(staging) / "snapshot"
        staged.mkdir()
        days = {}
        for day, rows in frame.groupby(frame.origin_ts_utc.dt.strftime("%Y-%m-%d")):
            path = staged / f"{day}.parquet"
            rows.to_parquet(path, index=False)
            days[day] = sha256_file(path)
        map_path = staged / "map.json"
        map_path.write_text(json.dumps(map_data, ensure_ascii=False), encoding="utf-8")
        manifest = {
            "format_version": 1,
            "mode": "historical_development_benchmark",
            "prepared_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "models": MODELS,
            "regions": REGIONS,
            "days": days,
            "origins": [o.isoformat() for o in expected_origins],
            "rows": len(frame),
            "map_sha256": sha256_file(map_path),
            "source_sha256": sources,
            "geography_source": metadata,
            "scope": "2023 validation fold; common eligible rows; no model refitting",
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        staged.rename(output)
    return manifest


class ExperimentStore:
    def __init__(self, path):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text())
        self.snapshot_id = sha256_file(path / "manifest.json")
        if (
            self.manifest["format_version"] != 1
            or self.manifest["models"] != MODELS
            or self.manifest["regions"] != REGIONS
        ):
            raise ValueError("Unsupported experiment snapshot")
        self.origins = set(self.manifest["origins"])
        if sha256_file(path / "map.json") != self.manifest["map_sha256"]:
            raise ValueError("Experiment map checksum mismatch")
        self.map = json.loads((path / "map.json").read_text())
        self._cached_day = lru_cache(maxsize=8)(self._day)

    def catalog(self):
        return {"snapshot_id": self.snapshot_id, **self.manifest, "map": self.map}

    def _day(self, day):
        path = self.path / f"{day}.parquet"
        if sha256_file(path) != self.manifest["days"][day]:
            raise ValueError("Experiment partition checksum mismatch")
        frame = pd.read_parquet(path)
        validate_rows(frame)
        if not frame.origin_ts_utc.dt.strftime("%Y-%m-%d").eq(day).all():
            raise ValueError("Experiment partition contains wrong date")
        return frame

    def forecast(self, origin):
        origin = utc_origin(origin)
        if origin.isoformat() not in self.origins:
            raise LookupError("Origin unavailable: select an hour from the experiment catalogue")
        frame = self._cached_day(origin.strftime("%Y-%m-%d"))
        rows = frame.loc[frame.origin_ts_utc.eq(origin)].copy()
        if len(rows) != len(REGIONS) * 24:
            raise ValueError("Experiment origin grid incomplete")
        # Apply the same evaluation mask to every model; actuals stay visible as observations.
        rows.loc[~rows.common_eligible, list(MODELS)] = np.nan
        return {
            "snapshot_id": self.snapshot_id,
            "origin_ts_utc": origin.isoformat(),
            "rows": json.loads(
                rows.to_json(orient="records", date_format="iso", double_precision=15)
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark", type=Path, default=Path("reports/regional_classical_benchmark/full")
    )
    parser.add_argument(
        "--geography",
        type=Path,
        default=Path("data/raw/geography/adminexpress-cog-2024-regions.geojson"),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = prepare(args.benchmark, args.geography, args.output)
    print(
        f"Prepared {manifest['rows']:,} rows / {len(manifest['origins']):,} origins "
        f"in {args.output}"
    )


if __name__ == "__main__":
    main()
