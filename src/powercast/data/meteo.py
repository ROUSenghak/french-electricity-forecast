"""Immutable ingestion and validation for Météo-France hourly climatology data."""

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import pandas as pd
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic

DEFAULT_CONFIG_PATH = Path("configs/weather_stations.yaml")
DEFAULT_OUTPUT_DIRECTORY = Path("artifacts/meteo")
DEFAULT_REPORT_DIRECTORY = Path("reports")
REQUIRED_COLUMNS = (
    "NUM_POSTE",
    "NOM_USUEL",
    "LAT",
    "LON",
    "ALTI",
    "AAAAMMJJHH",
    "T",
    "QT",
)
TEMPERATURE_QUALITY_LABELS = {
    0: "protected",
    1: "validated",
    2: "doubtful",
    9: "filtered",
}
MINIMUM_SELECTED_STATION_COVERAGE = 0.99
RESOURCE_TITLE_PATTERN = re.compile(
    r"HOR_departement_(?P<department>\d{2,3})_periode_"
    r"(?P<start_year>\d{4})-(?P<end_year>\d{4})"
)


class MeteoValidationError(ValueError):
    """Raised when Météo-France data violates the expected source contract."""


@dataclass(frozen=True)
class StationConfig:
    """One selected station and its documented geographical role."""

    station_id: str
    expected_name: str
    department: str
    geographic_role: str


@dataclass(frozen=True)
class MeteoConfig:
    """Version-controlled Météo-France source and station configuration."""

    dataset_id: str
    publisher: str
    source_page: str
    api_url: str
    license_name: str
    raw_directory: Path
    default_start_utc: pd.Timestamp
    default_end_utc: pd.Timestamp
    timeout_seconds: float
    max_attempts: int
    retry_backoff_seconds: float
    stations: tuple[StationConfig, ...]

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG_PATH) -> "MeteoConfig":
        """Load and validate the official weather source configuration."""

        with path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        try:
            dataset = payload["dataset"]
            ingestion = payload["ingestion"]
            stations = tuple(
                StationConfig(
                    station_id=str(item["station_id"]),
                    expected_name=str(item["expected_name"]),
                    department=str(item["department"]),
                    geographic_role=str(item["geographic_role"]),
                )
                for item in payload["stations"]
            )
            config = cls(
                dataset_id=str(dataset["id"]),
                publisher=str(dataset["publisher"]),
                source_page=str(dataset["source_page"]),
                api_url=str(dataset["api_url"]),
                license_name=str(dataset["license"]),
                raw_directory=Path(ingestion["raw_directory"]),
                default_start_utc=_utc_timestamp(
                    ingestion["default_start_utc"], name="default_start_utc"
                ),
                default_end_utc=_utc_timestamp(
                    ingestion["default_end_utc"], name="default_end_utc"
                ),
                timeout_seconds=float(ingestion["timeout_seconds"]),
                max_attempts=int(ingestion["max_attempts"]),
                retry_backoff_seconds=float(ingestion["retry_backoff_seconds"]),
                stations=stations,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid Météo-France configuration: {path}") from error
        if config.default_start_utc >= config.default_end_utc:
            raise ValueError("default_start_utc must be earlier than default_end_utc")
        if not 8 <= len(config.stations) <= 12:
            raise ValueError("Select between 8 and 12 Météo-France stations")
        station_ids = [station.station_id for station in config.stations]
        if len(station_ids) != len(set(station_ids)):
            raise ValueError("Météo-France station identifiers must be unique")
        for station in config.stations:
            if not re.fullmatch(r"\d{8}", station.station_id):
                raise ValueError(f"Invalid station identifier: {station.station_id}")
            if not station.station_id.startswith(station.department):
                raise ValueError(
                    f"Station {station.station_id} does not match department {station.department}"
                )
        return config


@dataclass(frozen=True)
class HourlyResource:
    """One official department-period bulk resource."""

    resource_id: str
    title: str
    department: str
    start_year: int
    end_year: int
    url: str
    last_modified: str | None
    filesize: int | None


@dataclass(frozen=True)
class DownloadResult:
    """An immutable raw file and checksum sidecar."""

    data_path: str
    metadata_path: str
    skipped_existing: bool
    size_bytes: int
    sha256: str


@dataclass
class MeteoBuild:
    """Canonical station/hour tables and inspectable quality evidence."""

    stations: pd.DataFrame
    hourly: pd.DataFrame
    national: pd.DataFrame
    quality: dict[str, Any]


def _utc_timestamp(value: str | pd.Timestamp, *, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return timestamp.tz_convert("UTC")


def discover_hourly_resources(
    config: MeteoConfig,
    *,
    start_utc: str | pd.Timestamp | None = None,
    end_utc: str | pd.Timestamp | None = None,
    client: httpx.Client | None = None,
) -> list[HourlyResource]:
    """Discover official department-period files through the data.gouv dataset API."""

    start = _utc_timestamp(start_utc or config.default_start_utc, name="start_utc")
    end = _utc_timestamp(end_utc or config.default_end_utc, name="end_utc")
    if start >= end:
        raise ValueError("start_utc must be earlier than end_utc")
    owns_client = client is None
    active_client = client or httpx.Client(timeout=config.timeout_seconds, follow_redirects=True)
    try:
        response = active_client.get(config.api_url)
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            active_client.close()
    if payload.get("slug") != config.dataset_id:
        raise MeteoValidationError("The data.gouv response does not match the configured dataset")

    departments = {station.department for station in config.stations}
    last_year = (end - pd.Timedelta(1, unit="ns")).year
    resources: list[HourlyResource] = []
    for item in payload.get("resources", []):
        match = RESOURCE_TITLE_PATTERN.fullmatch(str(item.get("title", "")))
        if match is None:
            continue
        department = match.group("department")
        start_year = int(match.group("start_year"))
        end_year = int(match.group("end_year"))
        if department not in departments or end_year < start.year or start_year > last_year:
            continue
        resources.append(
            HourlyResource(
                resource_id=str(item["id"]),
                title=str(item["title"]),
                department=department,
                start_year=start_year,
                end_year=end_year,
                url=str(item["url"]),
                last_modified=item.get("last_modified"),
                filesize=int(item["filesize"]) if item.get("filesize") is not None else None,
            )
        )
    resources.sort(key=lambda item: (item.department, item.start_year))
    covered = {
        (department, year)
        for item in resources
        for department in [item.department]
        for year in range(max(item.start_year, start.year), min(item.end_year, last_year) + 1)
    }
    expected = {
        (department, year)
        for department in departments
        for year in range(start.year, last_year + 1)
    }
    missing = sorted(expected - covered)
    if missing:
        raise MeteoValidationError(f"Official bulk resources do not cover: {missing}")
    return resources


def _metadata_path(path: Path) -> Path:
    return Path(f"{path}.metadata.json")


def download_hourly_resource(
    config: MeteoConfig,
    resource: HourlyResource,
    *,
    client: httpx.Client | None = None,
) -> DownloadResult:
    """Download one official gzip resource without overwriting immutable evidence."""

    config.raw_directory.mkdir(parents=True, exist_ok=True)
    filename = Path(urlparse(resource.url).path).name
    if not filename.endswith(".csv.gz"):
        raise MeteoValidationError(f"Unexpected hourly resource filename: {filename}")
    target = config.raw_directory / filename
    metadata_path = _metadata_path(target)
    if target.exists():
        if not metadata_path.exists():
            raise FileExistsError(f"Raw weather file has no metadata sidecar: {target}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checksum = sha256_file(target)
        if metadata.get("sha256") != checksum:
            raise MeteoValidationError(f"Checksum mismatch for existing raw file: {target}")
        return DownloadResult(
            str(target), str(metadata_path), True, target.stat().st_size, checksum
        )

    temporary = target.with_suffix(target.suffix + ".part")
    owns_client = client is None
    active_client = client or httpx.Client(timeout=config.timeout_seconds, follow_redirects=True)
    try:
        for attempt in range(1, config.max_attempts + 1):
            temporary.unlink(missing_ok=True)
            try:
                with active_client.stream("GET", resource.url) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_bytes():
                            stream.write(chunk)
                break
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == config.max_attempts:
                    raise
                time.sleep(config.retry_backoff_seconds * 2 ** (attempt - 1))
        _read_header(temporary)
        temporary.replace(target)
        checksum = sha256_file(target)
        metadata = {
            "dataset_id": config.dataset_id,
            "publisher": config.publisher,
            "source_page": config.source_page,
            "license": config.license_name,
            "resource": asdict(resource),
            "downloaded_at": datetime.now(UTC).isoformat(),
            "data_path": str(target),
            "size_bytes": target.stat().st_size,
            "sha256": checksum,
            "columns": list(_read_header(target)),
        }
        write_json_atomic(metadata, metadata_path)
        return DownloadResult(
            str(target), str(metadata_path), False, target.stat().st_size, checksum
        )
    finally:
        temporary.unlink(missing_ok=True)
        if owns_client:
            active_client.close()


def _read_header(path: Path) -> tuple[str, ...]:
    try:
        columns = tuple(pd.read_csv(path, sep=";", nrows=0, compression="gzip").columns)
    except (OSError, ValueError) as error:
        raise MeteoValidationError(f"Cannot read Météo-France gzip CSV: {path}") from error
    missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
    if missing:
        raise MeteoValidationError(f"Météo-France file is missing columns {missing}: {path}")
    return columns


def raw_hourly_paths(config: MeteoConfig) -> list[Path]:
    """Return checksum-verified local hourly bulk files."""

    paths = sorted(config.raw_directory.glob("*.csv.gz"))
    if not paths:
        raise MeteoValidationError(f"No raw Météo-France hourly files in {config.raw_directory}")
    for path in paths:
        metadata_path = _metadata_path(path)
        if not metadata_path.exists():
            raise MeteoValidationError(f"Missing metadata sidecar: {path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("sha256") != sha256_file(path):
            raise MeteoValidationError(f"Checksum mismatch: {path}")
        _read_header(path)
    return paths


def _selected_rows(path: Path, station_ids: set[str]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    dtypes = {"NUM_POSTE": "string", "NOM_USUEL": "string", "AAAAMMJJHH": "string"}
    for chunk in pd.read_csv(
        path,
        sep=";",
        usecols=list(REQUIRED_COLUMNS),
        dtype=dtypes,
        chunksize=250_000,
        low_memory=False,
    ):
        selected = chunk[chunk["NUM_POSTE"].isin(station_ids)]
        if not selected.empty:
            frames.append(selected.copy())
    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    result = pd.concat(frames, ignore_index=True)
    result["source_file"] = path.name
    return result


def build_meteo_archive(
    config: MeteoConfig,
    *,
    start_utc: str | pd.Timestamp | None = None,
    end_utc: str | pd.Timestamp | None = None,
) -> MeteoBuild:
    """Build explicit station/hour grids and an unweighted national median temperature."""

    start = _utc_timestamp(start_utc or config.default_start_utc, name="start_utc")
    end = _utc_timestamp(end_utc or config.default_end_utc, name="end_utc")
    if start >= end:
        raise ValueError("start_utc must be earlier than end_utc")
    station_ids = {station.station_id for station in config.stations}
    source_frames = [_selected_rows(path, station_ids) for path in raw_hourly_paths(config)]
    source = pd.concat(source_frames, ignore_index=True)
    source["ts_utc"] = pd.to_datetime(
        source["AAAAMMJJHH"], format="%Y%m%d%H", utc=True, errors="coerce"
    )
    if source["ts_utc"].isna().any():
        raise MeteoValidationError("Selected Météo-France rows contain invalid UTC hours")
    source = source[(source["ts_utc"] >= start) & (source["ts_utc"] < end)].copy()
    found_ids = set(source["NUM_POSTE"].astype(str))
    missing_ids = sorted(station_ids - found_ids)
    if missing_ids:
        raise MeteoValidationError(
            f"Selected stations are absent from the raw archive: {missing_ids}"
        )
    duplicated = source.duplicated(["NUM_POSTE", "ts_utc"], keep=False)
    if duplicated.any():
        values = source.loc[duplicated, ["NUM_POSTE", "ts_utc"]].head().to_dict("records")
        raise MeteoValidationError(f"Duplicate station/hour observations: {values}")

    source["temperature_c"] = pd.to_numeric(source["T"], errors="coerce")
    source["temperature_quality_code"] = pd.to_numeric(source["QT"], errors="coerce").astype("Int8")
    invalid_temperature = source["temperature_c"].notna() & ~source["temperature_c"].between(
        -80, 60
    )
    if invalid_temperature.any():
        raise MeteoValidationError("Selected rows contain physically implausible temperature")
    invalid_quality = source["temperature_quality_code"].notna() & ~source[
        "temperature_quality_code"
    ].isin(TEMPERATURE_QUALITY_LABELS)
    if invalid_quality.any():
        raise MeteoValidationError("Selected rows contain unknown temperature quality codes")
    missing_quality = source["temperature_c"].notna() & source["temperature_quality_code"].isna()
    if missing_quality.any():
        raise MeteoValidationError("Temperature observations have no quality code")

    station_rows: list[dict[str, Any]] = []
    station_by_id = {station.station_id: station for station in config.stations}
    for station_id, group in source.groupby("NUM_POSTE", sort=True):
        metadata = group[["NOM_USUEL", "LAT", "LON", "ALTI"]].drop_duplicates()
        if len(metadata) != 1:
            raise MeteoValidationError(
                f"Station {station_id} has changing name or coordinates: {len(metadata)} variants"
            )
        row = metadata.iloc[0]
        configured = station_by_id[str(station_id)]
        if str(row["NOM_USUEL"]) != configured.expected_name:
            raise MeteoValidationError(f"Station {station_id} name changed: {row['NOM_USUEL']!r}")
        station_rows.append(
            {
                "station_id": str(station_id),
                "station_name": str(row["NOM_USUEL"]),
                "latitude": float(row["LAT"]),
                "longitude": float(row["LON"]),
                "altitude_m": int(row["ALTI"]),
                "department": configured.department,
                "geographic_role": configured.geographic_role,
            }
        )
    stations = pd.DataFrame(station_rows).sort_values("station_id").reset_index(drop=True)

    expected_hours = pd.date_range(start, end, freq="h", inclusive="left", name="ts_utc")
    expected_index = pd.MultiIndex.from_product(
        [sorted(station_ids), expected_hours], names=["station_id", "ts_utc"]
    )
    selected = source.rename(columns={"NUM_POSTE": "station_id"}).set_index(
        ["station_id", "ts_utc"]
    )[["temperature_c", "temperature_quality_code", "source_file"]]
    hourly = selected.reindex(expected_index).reset_index()
    hourly["temperature_quality_status"] = hourly["temperature_quality_code"].map(
        TEMPERATURE_QUALITY_LABELS
    )

    usable = hourly["temperature_c"].where(hourly["temperature_quality_code"].ne(2))
    grouped = hourly.assign(usable_temperature_c=usable).groupby("ts_utc", sort=True)
    national = grouped.agg(
        temperature_c=("usable_temperature_c", "median"),
        station_count=("usable_temperature_c", "count"),
        reported_station_count=("temperature_c", "count"),
        doubtful_station_count=(
            "temperature_quality_code",
            lambda values: int(values.eq(2).sum()),
        ),
    ).reset_index()
    national["station_count"] = national["station_count"].astype("int16")
    national["reported_station_count"] = national["reported_station_count"].astype("int16")
    national["doubtful_station_count"] = national["doubtful_station_count"].astype("int16")

    station_quality: list[dict[str, Any]] = []
    expected_count = len(expected_hours)
    for station in config.stations:
        rows = hourly[hourly["station_id"].eq(station.station_id)]
        observed = int(rows["temperature_c"].notna().sum())
        missing = rows["temperature_c"].isna()
        gap_groups = missing.ne(missing.shift()).cumsum()
        maximum_gap = (
            int(rows.loc[missing].groupby(gap_groups[missing]).size().max()) if missing.any() else 0
        )
        coverage_rate = observed / expected_count
        if coverage_rate < MINIMUM_SELECTED_STATION_COVERAGE:
            raise MeteoValidationError(
                f"Station {station.station_id} temperature coverage {coverage_rate:.4%} "
                f"is below {MINIMUM_SELECTED_STATION_COVERAGE:.0%}"
            )
        yearly = rows.assign(year=rows["ts_utc"].dt.year).groupby("year")["temperature_c"]
        station_quality.append(
            {
                "station_id": station.station_id,
                "station_name": station.expected_name,
                "expected_hours": expected_count,
                "observed_temperature_hours": observed,
                "missing_temperature_hours": expected_count - observed,
                "coverage_rate": coverage_rate,
                "maximum_consecutive_missing_hours": maximum_gap,
                "minimum_temperature_c": float(rows["temperature_c"].min()),
                "maximum_temperature_c": float(rows["temperature_c"].max()),
                "doubtful_temperature_hours": int(rows["temperature_quality_code"].eq(2).sum()),
                "quality_code_distribution": {
                    str(int(code)): int(count)
                    for code, count in rows["temperature_quality_code"]
                    .value_counts()
                    .sort_index()
                    .items()
                },
                "yearly_coverage_rate": {
                    str(int(year)): float(values.notna().mean()) for year, values in yearly
                },
            }
        )
    national_yearly = national.assign(year=national["ts_utc"].dt.year).groupby("year")[
        "station_count"
    ]
    quality: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": {
            "dataset_id": config.dataset_id,
            "publisher": config.publisher,
            "source_page": config.source_page,
            "license": config.license_name,
            "raw_file_count": len(source_frames),
            "checksums_verified": True,
            "timestamp_semantics": "AAAAMMJJHH is UTC for metropolitan France",
        },
        "period": {
            "start_utc_inclusive": start.isoformat(),
            "end_utc_exclusive": end.isoformat(),
            "expected_hour_count": expected_count,
        },
        "station_count": len(config.stations),
        "canonical_station_hour_rows": int(len(hourly)),
        "duplicate_station_hour_rows": int(hourly.duplicated(["station_id", "ts_utc"]).sum()),
        "station_quality": station_quality,
        "national_quality": {
            "hour_count": int(len(national)),
            "missing_temperature_hours": int(national["temperature_c"].isna().sum()),
            "station_count_distribution": {
                str(int(count)): int(rows)
                for count, rows in national["station_count"].value_counts().sort_index().items()
            },
            "minimum_station_count": int(national["station_count"].min()),
            "maximum_station_count": int(national["station_count"].max()),
            "doubtful_values_excluded_from_median": int(
                hourly["temperature_quality_code"].eq(2).sum()
            ),
            "yearly_station_count": {
                str(int(year)): {
                    "minimum": int(values.min()),
                    "mean": float(values.mean()),
                }
                for year, values in national_yearly
            },
            "imputation_performed": False,
        },
        "methodology": {
            "national_temperature": "unweighted median of non-doubtful station temperatures",
            "doubtful_quality_code": 2,
            "availability_caveat": (
                "The climatology archive does not provide historical publication timestamps; "
                "feature code must not equate observation time with availability time."
            ),
        },
    }
    return MeteoBuild(stations=stations, hourly=hourly, national=national, quality=quality)


def write_meteo_archive(
    build: MeteoBuild,
    *,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    report_directory: Path = DEFAULT_REPORT_DIRECTORY,
) -> dict[str, str]:
    """Write canonical weather tables and their machine-readable quality report."""

    output_directory.mkdir(parents=True, exist_ok=True)
    report_directory.mkdir(parents=True, exist_ok=True)
    station_path = output_directory / "weather_station.parquet"
    hourly_path = output_directory / "weather_hourly.parquet"
    national_path = output_directory / "weather_fr_hourly.parquet"
    quality_path = report_directory / "meteo_data_quality.json"
    build.stations.to_parquet(station_path, index=False)
    build.hourly.to_parquet(hourly_path, index=False)
    build.national.to_parquet(national_path, index=False)
    write_json_atomic(build.quality, quality_path)
    return {
        "station_path": str(station_path),
        "hourly_path": str(hourly_path),
        "national_path": str(national_path),
        "quality_path": str(quality_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="Download immutable official hourly bulk files")
    build = subparsers.add_parser("build", help="Build canonical station and national weather")
    build.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    build.add_argument("--report-directory", type=Path, default=DEFAULT_REPORT_DIRECTORY)
    postgres = subparsers.add_parser(
        "load-postgres", help="Load previously built canonical weather Parquet files"
    )
    postgres.add_argument("--input-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    postgres.add_argument("--database-url-env", default="POWERCAST_DATABASE_URL")
    validate = subparsers.add_parser("validate", help="Validate one raw gzip CSV header")
    validate.add_argument("path", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = MeteoConfig.from_yaml(args.config)
    if args.command == "validate":
        print(json.dumps({"path": str(args.path), "columns": list(_read_header(args.path))}))
        return
    if args.command == "download":
        resources = discover_hourly_resources(config)
        results: list[dict[str, Any]] = []
        with httpx.Client(timeout=config.timeout_seconds, follow_redirects=True) as client:
            for resource in resources:
                result = download_hourly_resource(config, resource, client=client)
                results.append(asdict(result))
                print(json.dumps(asdict(result), ensure_ascii=False), flush=True)
        print(json.dumps({"files": len(results)}, indent=2))
        return
    if args.command == "load-postgres":
        database_url = os.environ.get(args.database_url_env)
        if not database_url:
            parser.error(f"Environment variable {args.database_url_env} is not set")
        try:
            import psycopg
        except ImportError as error:
            raise RuntimeError(
                "PostgreSQL loading requires the 'postgres' project extra"
            ) from error
        from powercast.data.meteo_postgres import load_weather_to_postgres

        with psycopg.connect(database_url) as connection:
            counts = load_weather_to_postgres(
                connection,
                stations=pd.read_parquet(args.input_directory / "weather_station.parquet"),
                hourly=pd.read_parquet(args.input_directory / "weather_hourly.parquet"),
                national=pd.read_parquet(args.input_directory / "weather_fr_hourly.parquet"),
            )
        print(json.dumps({"tables": counts}, indent=2))
        return
    build = build_meteo_archive(config)
    paths = write_meteo_archive(
        build,
        output_directory=args.output_directory,
        report_directory=args.report_directory,
    )
    print(json.dumps({"paths": paths, "quality": build.quality}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
