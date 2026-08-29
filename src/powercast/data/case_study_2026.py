"""Isolated acquisition and normalization for the external 2026 heat case study."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.meteo import (
    MeteoConfig,
    build_meteo_archive,
    discover_hourly_resources,
    download_hourly_resource,
)

DEFAULT_CONFIG_PATH = Path("configs/case_study_2026.yaml")
REQUIRED_RTE_COLUMNS = ("nature", "date_heure", "consommation")


class CaseStudyValidationError(ValueError):
    """Raised when a recent-source snapshot violates the case-study contract."""


@dataclass(frozen=True)
class CaseStudyConfig:
    """Versioned source and period contract for the external 2026 snapshot."""

    case_study_id: str
    start_utc: pd.Timestamp
    requested_end_utc: pd.Timestamp
    source_inspection_end_utc: pd.Timestamp
    raw_directory: Path
    artifact_directory: Path
    quality_report: Path
    rte_publisher: str
    rte_real_time: dict[str, str]
    rte_consolidated: dict[str, str]
    meteo_station_config: Path
    meteo_source_status: str
    official_heatwave_source: str
    official_heatwave_periods: tuple[dict[str, str], ...]

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG_PATH) -> "CaseStudyConfig":
        """Load the frozen snapshot contract."""

        with path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        case = payload["case_study"]
        rte = payload["rte"]
        meteo = payload["meteo"]
        heatwaves = payload["official_heatwaves"]
        config = cls(
            case_study_id=str(case["id"]),
            start_utc=_utc_timestamp(case["start_utc_inclusive"]),
            requested_end_utc=_utc_timestamp(case["requested_end_utc_exclusive"]),
            source_inspection_end_utc=_utc_timestamp(case["source_inspection_end_utc_exclusive"]),
            raw_directory=Path(case["raw_directory"]),
            artifact_directory=Path(case["artifact_directory"]),
            quality_report=Path(case["quality_report"]),
            rte_publisher=str(rte["publisher"]),
            rte_real_time={key: str(value) for key, value in rte["real_time"].items()},
            rte_consolidated={key: str(value) for key, value in rte["consolidated"].items()},
            meteo_station_config=Path(meteo["station_config"]),
            meteo_source_status=str(meteo["source_status"]),
            official_heatwave_source=str(heatwaves["source"]),
            official_heatwave_periods=tuple(heatwaves["periods"]),
        )
        if not (config.start_utc < config.requested_end_utc <= config.source_inspection_end_utc):
            raise ValueError("Invalid 2026 case-study period ordering")
        return config


def _utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError("Case-study timestamps must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _rte_paths(config: CaseStudyConfig, dataset_id: str) -> tuple[Path, Path]:
    snapshot_date = config.requested_end_utc.strftime("%Y%m%d")
    data_path = config.raw_directory / "rte" / f"{dataset_id}_snapshot_{snapshot_date}.csv"
    return data_path, Path(f"{data_path}.metadata.json")


def _download_rte_dataset(
    config: CaseStudyConfig,
    source: dict[str, str],
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Download one immutable official RTE dataset snapshot and checksum sidecar."""

    data_path, metadata_path = _rte_paths(config, source["dataset_id"])
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if data_path.exists():
        if not metadata_path.exists():
            raise FileExistsError(f"RTE snapshot has no metadata sidecar: {data_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sha256") != sha256_file(data_path):
            raise CaseStudyValidationError(f"RTE snapshot checksum mismatch: {data_path}")
        return metadata

    where = f'date_heure >= "{config.start_utc.isoformat()}"'
    temporary = data_path.with_suffix(".csv.part")
    owns_client = client is None
    active_client = client or httpx.Client(timeout=300, follow_redirects=True)
    try:
        with active_client.stream(
            "GET",
            source["export_url"],
            params={
                "where": where,
                "timezone": "UTC",
                "use_labels": "false",
                "delimiter": ";",
            },
        ) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
        columns = pd.read_csv(temporary, sep=";", nrows=0, encoding="utf-8-sig").columns
        missing = sorted(set(REQUIRED_RTE_COLUMNS) - set(columns))
        if missing:
            raise CaseStudyValidationError(f"RTE snapshot is missing columns: {missing}")
        temporary.replace(data_path)
        metadata = {
            "dataset_id": source["dataset_id"],
            "publisher": config.rte_publisher,
            "source_page": source["source_page"],
            "source_status": source["source_status"],
            "downloaded_at": datetime.now(UTC).isoformat(),
            "request_where": where,
            "data_path": str(data_path),
            "size_bytes": data_path.stat().st_size,
            "sha256": sha256_file(data_path),
            "columns": list(columns),
        }
        write_json_atomic(metadata, metadata_path)
        return metadata
    finally:
        temporary.unlink(missing_ok=True)
        if owns_client:
            active_client.close()


def download_rte_snapshots(config: CaseStudyConfig) -> dict[str, dict[str, Any]]:
    """Download the complementary consolidated and rolling real-time RTE snapshots."""

    with httpx.Client(timeout=300, follow_redirects=True) as client:
        return {
            "consolidated": _download_rte_dataset(config, config.rte_consolidated, client=client),
            "real_time": _download_rte_dataset(config, config.rte_real_time, client=client),
        }


def download_weather_snapshot(config: CaseStudyConfig) -> list[dict[str, Any]]:
    """Download immutable current Météo-France bulk resources for the frozen stations."""

    base = MeteoConfig.from_yaml(config.meteo_station_config)
    recent = replace(
        base,
        raw_directory=config.raw_directory / "meteo",
        default_start_utc=config.start_utc,
        default_end_utc=config.source_inspection_end_utc,
    )
    resources = discover_hourly_resources(recent)
    current_resources = [resource for resource in resources if resource.end_year >= 2026]
    if len(current_resources) != len(recent.stations):
        raise CaseStudyValidationError(
            "Expected one current Météo-France resource per frozen station department"
        )
    results = [download_hourly_resource(recent, resource) for resource in current_resources]
    return [asdict(result) for result in results]


def read_rte_snapshot(config: CaseStudyConfig, source_config: dict[str, str]) -> pd.DataFrame:
    """Read and validate the official RTE quarter-hour snapshot."""

    data_path, metadata_path = _rte_paths(config, source_config["dataset_id"])
    if not data_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Download the 2026 RTE snapshot before building artifacts")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("sha256") != sha256_file(data_path):
        raise CaseStudyValidationError(f"RTE snapshot checksum mismatch: {data_path}")
    source = pd.read_csv(data_path, sep=";", encoding="utf-8-sig", low_memory=False)
    missing = sorted(set(REQUIRED_RTE_COLUMNS) - set(source.columns))
    if missing:
        raise CaseStudyValidationError(f"RTE snapshot is missing columns: {missing}")
    source["ts_utc"] = pd.to_datetime(source["date_heure"], utc=True, errors="coerce")
    source["load_mw"] = pd.to_numeric(source["consommation"], errors="coerce")
    source["source_dataset"] = source_config["dataset_id"]
    if source["ts_utc"].isna().any():
        raise CaseStudyValidationError("RTE snapshot contains invalid timestamps")
    source = source.loc[source["ts_utc"].ge(config.start_utc)].copy()
    if source["ts_utc"].duplicated().any():
        raise CaseStudyValidationError("RTE snapshot contains duplicate UTC timestamps")
    return source.sort_values("ts_utc").reset_index(drop=True)


def aggregate_realtime_load(source: pd.DataFrame) -> pd.DataFrame:
    """Match the benchmark target by averaging valid :00 and :30 real-time readings."""

    half_hour = source.loc[source["ts_utc"].dt.minute.isin([0, 30])].copy()
    half_hour["hour_utc"] = half_hour["ts_utc"].dt.floor("h")
    aggregations: dict[str, tuple[str, Any]] = {
        "load_mw": ("load_mw", "mean"),
        "observation_count": ("load_mw", "count"),
    }
    if "nature" in half_hour:
        aggregations["source_status"] = (
            "nature",
            lambda values: " / ".join(sorted(values.dropna().unique())),
        )
    grouped = half_hour.groupby("hour_utc", sort=True).agg(**aggregations)
    grouped.loc[grouped["observation_count"].ne(2), "load_mw"] = pd.NA
    return grouped.reset_index().rename(columns={"hour_utc": "ts_utc"})


def _last_complete_day(
    frame: pd.DataFrame,
    *,
    timestamp: str,
    value: str,
    expected_observations: int,
) -> pd.Timestamp | None:
    valid = frame.loc[frame[value].notna(), [timestamp]].copy()
    if valid.empty:
        return None
    valid["day_utc"] = valid[timestamp].dt.floor("D")
    counts = valid.groupby("day_utc").size()
    complete = counts.loc[counts.eq(expected_observations)]
    return None if complete.empty else pd.Timestamp(complete.index.max())


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def build_case_study(config: CaseStudyConfig) -> dict[str, Any]:
    """Build separate, comparable 2026 load/weather artifacts and quality evidence."""

    rte_consolidated = read_rte_snapshot(config, config.rte_consolidated)
    rte_real_time = read_rte_snapshot(config, config.rte_real_time)
    rte_source = pd.concat([rte_consolidated, rte_real_time], ignore_index=True).sort_values(
        "ts_utc"
    )
    duplicated_rte = rte_source["ts_utc"].duplicated(keep=False)
    if duplicated_rte.any():
        sample = rte_source.loc[
            duplicated_rte, ["ts_utc", "nature", "load_mw", "source_dataset"]
        ].head()
        raise CaseStudyValidationError(
            f"Consolidated and real-time RTE snapshots overlap: {sample.to_dict('records')}"
        )
    rte_hourly_all = aggregate_realtime_load(rte_source)

    base = MeteoConfig.from_yaml(config.meteo_station_config)
    recent = replace(
        base,
        raw_directory=config.raw_directory / "meteo",
        default_start_utc=config.start_utc,
        default_end_utc=config.source_inspection_end_utc,
    )
    weather_build = build_meteo_archive(recent)

    latest_rte = rte_source.loc[rte_source["load_mw"].notna(), "ts_utc"].max()
    observed_weather = weather_build.hourly.loc[
        weather_build.hourly["temperature_c"].notna(), "ts_utc"
    ]
    latest_weather = observed_weather.max()
    last_rte_day = _last_complete_day(
        rte_source.loc[
            rte_source["ts_utc"].dt.minute.isin([0, 30])
            & rte_source["ts_utc"].lt(config.requested_end_utc)
        ],
        timestamp="ts_utc",
        value="load_mw",
        expected_observations=48,
    )
    last_weather_day = _last_complete_day(
        weather_build.national.loc[weather_build.national["ts_utc"].lt(config.requested_end_utc)],
        timestamp="ts_utc",
        value="temperature_c",
        expected_observations=24,
    )
    if last_rte_day is None or last_weather_day is None:
        raise CaseStudyValidationError("No complete common RTE/weather day is available")
    common_end = min(
        config.requested_end_utc,
        pd.Timestamp(last_rte_day).as_unit("ns") + pd.Timedelta(24, unit="h"),
        pd.Timestamp(last_weather_day).as_unit("ns") + pd.Timedelta(24, unit="h"),
    )

    expected_hours = pd.DataFrame(
        {"ts_utc": pd.date_range(config.start_utc, common_end, freq="h", inclusive="left")}
    )
    rte_hourly = expected_hours.merge(rte_hourly_all, on="ts_utc", how="left")
    rte_hourly["observation_count"] = rte_hourly["observation_count"].fillna(0).astype("int8")
    rte_hourly["source_status"] = rte_hourly["source_status"].fillna("missing")
    weather_national = expected_hours.merge(
        weather_build.national, on="ts_utc", how="left", validate="one_to_one"
    )
    station_hourly = weather_build.hourly.loc[
        weather_build.hourly["ts_utc"].ge(config.start_utc)
        & weather_build.hourly["ts_utc"].lt(common_end)
    ].copy()
    joined = rte_hourly.merge(
        weather_national[["ts_utc", "temperature_c", "station_count"]],
        on="ts_utc",
        how="left",
        validate="one_to_one",
    )

    if joined["ts_utc"].duplicated().any():
        raise CaseStudyValidationError("Duplicate hourly timestamps after case-study join")

    paths = {
        "rte_hourly": config.artifact_directory / "rte_load_hourly.parquet",
        "weather_hourly": config.artifact_directory / "weather_fr_hourly.parquet",
        "weather_station_hourly": config.artifact_directory / "weather_station_hourly.parquet",
        "joined_hourly": config.artifact_directory / "case_study_hourly.parquet",
    }
    _write_parquet_atomic(rte_hourly, paths["rte_hourly"])
    _write_parquet_atomic(weather_national, paths["weather_hourly"])
    _write_parquet_atomic(station_hourly, paths["weather_station_hourly"])
    _write_parquet_atomic(joined, paths["joined_hourly"])

    rte_raw = {}
    for source_name, source_config in {
        "consolidated": config.rte_consolidated,
        "real_time": config.rte_real_time,
    }.items():
        data_path, metadata_path = _rte_paths(config, source_config["dataset_id"])
        rte_raw[source_name] = {
            "dataset_id": source_config["dataset_id"],
            "source_page": source_config["source_page"],
            "source_status": source_config["source_status"],
            "data_path": str(data_path),
            "metadata_path": str(metadata_path),
            "sha256": sha256_file(data_path),
        }
    weather_metadata = sorted((config.raw_directory / "meteo").glob("*.metadata.json"))
    quality = {
        "case_study_id": config.case_study_id,
        "generated_at": datetime.now(UTC).isoformat(),
        "separation": {
            "core_benchmark_modified": False,
            "role": "external descriptive case study; not model or feature selection",
        },
        "period": {
            "start_utc_inclusive": config.start_utc.isoformat(),
            "requested_end_utc_exclusive": config.requested_end_utc.isoformat(),
            "actual_common_end_utc_exclusive": common_end.isoformat(),
            "latest_rte_observation_utc": latest_rte.isoformat(),
            "latest_weather_observation_utc": latest_weather.isoformat(),
        },
        "rte": {
            "publisher": config.rte_publisher,
            "sources": rte_raw,
            "source_rows_in_analysis_window": int(
                (
                    rte_source["ts_utc"].ge(config.start_utc) & rte_source["ts_utc"].lt(common_end)
                ).sum()
            ),
            "consolidated_rows_in_analysis_window": int(
                (
                    rte_consolidated["ts_utc"].ge(config.start_utc)
                    & rte_consolidated["ts_utc"].lt(common_end)
                    & rte_consolidated["load_mw"].notna()
                ).sum()
            ),
            "real_time_rows_in_analysis_window": int(
                (
                    rte_real_time["ts_utc"].ge(config.start_utc)
                    & rte_real_time["ts_utc"].lt(common_end)
                    & rte_real_time["load_mw"].notna()
                ).sum()
            ),
            "hourly_rows": len(rte_hourly),
            "missing_hourly_load": int(rte_hourly["load_mw"].isna().sum()),
            "duplicate_timestamps": int(rte_hourly["ts_utc"].duplicated().sum()),
            "source_status_distribution": {
                str(status): int(count)
                for status, count in rte_hourly["source_status"].value_counts().items()
            },
        },
        "weather": {
            "publisher": base.publisher,
            "source_page": base.source_page,
            "source_status": config.meteo_source_status,
            "hourly_rows": len(weather_national),
            "missing_national_temperature": int(weather_national["temperature_c"].isna().sum()),
            "duplicate_timestamps": int(weather_national["ts_utc"].duplicated().sum()),
            "minimum_station_count": int(weather_national["station_count"].min()),
            "station_temperature_missing": int(station_hourly["temperature_c"].isna().sum()),
            "raw_resources": [
                {
                    "metadata_path": str(path),
                    "sha256": json.loads(path.read_text(encoding="utf-8"))["sha256"],
                }
                for path in weather_metadata
            ],
        },
        "join": {
            "hourly_rows": len(joined),
            "rows_with_load_and_weather": int(
                joined[["load_mw", "temperature_c"]].notna().all(axis=1).sum()
            ),
        },
        "official_heatwaves": {
            "source": config.official_heatwave_source,
            "periods": list(config.official_heatwave_periods),
        },
        "artifacts": {name: str(path) for name, path in paths.items()},
    }
    write_json_atomic(quality, config.quality_report)
    return quality


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "build", "all"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = CaseStudyConfig.from_yaml(args.config)
    result: dict[str, Any] = {}
    if args.command in {"download", "all"}:
        result["rte"] = download_rte_snapshots(config)
        result["weather"] = download_weather_snapshot(config)
    if args.command in {"build", "all"}:
        result["quality"] = build_case_study(config)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
