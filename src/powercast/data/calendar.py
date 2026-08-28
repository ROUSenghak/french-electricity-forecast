"""Immutable ingestion and validation for official French calendar data."""

import argparse
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic

DEFAULT_CONFIG_PATH = Path("configs/calendar.yaml")
DEFAULT_OUTPUT_DIRECTORY = Path("artifacts/calendar")
DEFAULT_REPORT_DIRECTORY = Path("reports")
REQUIRED_SCHOOL_FIELDS = {
    "description",
    "population",
    "start_date",
    "end_date",
    "location",
    "zones",
    "annee_scolaire",
}


class CalendarValidationError(ValueError):
    """Raised when calendar source data violates its expected contract."""


@dataclass(frozen=True)
class ArchiveDocument:
    """One official archived calendar document."""

    document_id: str
    publisher: str
    source_page: str
    url: str
    filename: str


@dataclass(frozen=True)
class SchoolInterval:
    """One local-date school-holiday interval with an exclusive end."""

    zone: str
    name: str
    start: date
    end_exclusive: date
    source_id: str


@dataclass(frozen=True)
class CalendarConfig:
    """Version-controlled source and period configuration."""

    start_local: date
    end_local_exclusive: date
    timezone: str
    raw_directory: Path
    timeout_seconds: float
    max_attempts: int
    retry_backoff_seconds: float
    public_dataset_id: str
    public_publisher: str
    public_source_page: str
    public_url_template: str
    public_license: str
    school_dataset_id: str
    school_publisher: str
    school_source_page: str
    school_export_url: str
    school_raw_filename: str
    school_license: str
    zones: tuple[str, ...]
    included_populations: tuple[str, ...]
    archive_documents: tuple[ArchiveDocument, ...]
    archive_intervals: tuple[SchoolInterval, ...]

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG_PATH) -> "CalendarConfig":
        """Load and validate calendar configuration."""

        with path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        try:
            period = payload["period"]
            ingestion = payload["ingestion"]
            public = payload["public_holidays"]
            school = payload["school_holidays"]
            documents = tuple(
                ArchiveDocument(
                    document_id=str(item["id"]),
                    publisher=str(item["publisher"]),
                    source_page=str(item["source_page"]),
                    url=str(item["url"]),
                    filename=str(item["filename"]),
                )
                for item in payload["archive_documents"]
            )
            intervals = tuple(
                SchoolInterval(
                    zone=str(zone),
                    name=str(item["name"]),
                    start=date.fromisoformat(str(item["start"])),
                    end_exclusive=date.fromisoformat(str(item["end_exclusive"])),
                    source_id=str(item["source_id"]),
                )
                for item in payload["archive_school_holiday_intervals"]
                for zone in item["zones"]
            )
            config = cls(
                start_local=date.fromisoformat(str(period["start_local"])),
                end_local_exclusive=date.fromisoformat(str(period["end_local_exclusive"])),
                timezone=str(period["timezone"]),
                raw_directory=Path(ingestion["raw_directory"]),
                timeout_seconds=float(ingestion["timeout_seconds"]),
                max_attempts=int(ingestion["max_attempts"]),
                retry_backoff_seconds=float(ingestion["retry_backoff_seconds"]),
                public_dataset_id=str(public["dataset_id"]),
                public_publisher=str(public["publisher"]),
                public_source_page=str(public["source_page"]),
                public_url_template=str(public["url_template"]),
                public_license=str(public["license"]),
                school_dataset_id=str(school["dataset_id"]),
                school_publisher=str(school["publisher"]),
                school_source_page=str(school["source_page"]),
                school_export_url=str(school["export_url"]),
                school_raw_filename=str(school["raw_filename"]),
                school_license=str(school["license"]),
                zones=tuple(str(value) for value in school["zones"]),
                included_populations=tuple(str(value) for value in school["included_populations"]),
                archive_documents=documents,
                archive_intervals=intervals,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid calendar configuration: {path}") from error
        if config.start_local >= config.end_local_exclusive:
            raise ValueError("start_local must be earlier than end_local_exclusive")
        if config.timezone != "Europe/Paris":
            raise ValueError("French calendar labels must use Europe/Paris")
        if config.zones != ("Zone A", "Zone B", "Zone C"):
            raise ValueError("The canonical calendar requires Zones A, B, and C")
        document_ids = {item.document_id for item in config.archive_documents}
        if len(document_ids) != len(config.archive_documents):
            raise ValueError("Archive document identifiers must be unique")
        for interval in config.archive_intervals:
            if interval.zone not in config.zones or interval.source_id not in document_ids:
                raise ValueError(f"Invalid archived school interval: {interval}")
            if interval.start >= interval.end_exclusive:
                raise ValueError(f"Empty archived school interval: {interval}")
        return config


@dataclass(frozen=True)
class DownloadResult:
    """One downloaded source and its checksum sidecar."""

    data_path: str
    metadata_path: str
    skipped_existing: bool
    size_bytes: int
    sha256: str


@dataclass
class CalendarBuild:
    """Canonical daily calendar and machine-readable quality evidence."""

    calendar_day: pd.DataFrame
    quality: dict[str, Any]


def _metadata_path(path: Path) -> Path:
    return Path(f"{path}.metadata.json")


def _validate_public_json(content: bytes) -> int:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise CalendarValidationError("Public-holiday response is not valid JSON") from error
    if not isinstance(payload, dict) or not payload:
        raise CalendarValidationError("Public-holiday response must be a non-empty object")
    for raw_date, name in payload.items():
        try:
            date.fromisoformat(raw_date)
        except (TypeError, ValueError) as error:
            raise CalendarValidationError(f"Invalid public-holiday date: {raw_date}") from error
        if not isinstance(name, str) or not name.strip():
            raise CalendarValidationError(f"Invalid public-holiday name for {raw_date}")
    return len(payload)


def _validate_school_json(content: bytes) -> int:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise CalendarValidationError("School-holiday export is not valid JSON") from error
    if not isinstance(payload, list) or not payload:
        raise CalendarValidationError("School-holiday export must be a non-empty array")
    for index, record in enumerate(payload):
        if not isinstance(record, dict):
            raise CalendarValidationError(f"School record {index} is not an object")
        missing = sorted(REQUIRED_SCHOOL_FIELDS - set(record))
        if missing:
            raise CalendarValidationError(f"School record {index} is missing {missing}")
    return len(payload)


def _validate_pdf(content: bytes) -> int | None:
    if not content.startswith(b"%PDF-"):
        raise CalendarValidationError("Archived Ministry calendar is not a PDF")
    return None


def _download_source(
    config: CalendarConfig,
    *,
    url: str,
    target: Path,
    source_metadata: dict[str, Any],
    validator: Callable[[bytes], int | None],
    client: httpx.Client,
) -> DownloadResult:
    config.raw_directory.mkdir(parents=True, exist_ok=True)
    metadata_path = _metadata_path(target)
    if target.exists():
        if not metadata_path.exists():
            raise FileExistsError(f"Raw calendar file has no metadata sidecar: {target}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        checksum = sha256_file(target)
        if metadata.get("sha256") != checksum:
            raise CalendarValidationError(f"Checksum mismatch for existing source: {target}")
        validator(target.read_bytes())
        return DownloadResult(
            str(target), str(metadata_path), True, target.stat().st_size, checksum
        )

    temporary = target.with_suffix(target.suffix + ".part")
    try:
        content: bytes | None = None
        headers: dict[str, str] = {}
        for attempt in range(1, config.max_attempts + 1):
            try:
                response = client.get(url)
                response.raise_for_status()
                content = response.content
                headers = {
                    key: value
                    for key, value in response.headers.items()
                    if key.lower() in {"content-type", "etag", "last-modified"}
                }
                break
            except (httpx.TransportError, httpx.HTTPStatusError):
                if attempt == config.max_attempts:
                    raise
                time.sleep(config.retry_backoff_seconds * 2 ** (attempt - 1))
        if content is None:
            raise RuntimeError(f"No response content received from {url}")
        record_count = validator(content)
        temporary.write_bytes(content)
        temporary.replace(target)
        checksum = sha256_file(target)
        metadata = {
            **source_metadata,
            "url": url,
            "downloaded_at": datetime.now(UTC).isoformat(),
            "data_path": str(target),
            "size_bytes": target.stat().st_size,
            "record_count": record_count,
            "sha256": checksum,
            "response_headers": headers,
        }
        write_json_atomic(metadata, metadata_path)
        return DownloadResult(
            str(target), str(metadata_path), False, target.stat().st_size, checksum
        )
    finally:
        temporary.unlink(missing_ok=True)


def download_calendar_sources(config: CalendarConfig) -> list[DownloadResult]:
    """Download all official inputs without overwriting existing raw evidence."""

    results: list[DownloadResult] = []
    with httpx.Client(timeout=config.timeout_seconds, follow_redirects=True) as client:
        final_local_year = (config.end_local_exclusive - timedelta(days=1)).year
        for year in range(config.start_local.year, final_local_year + 1):
            url = config.public_url_template.format(year=year)
            target = config.raw_directory / f"public_holidays_metropole_{year}.json"
            results.append(
                _download_source(
                    config,
                    url=url,
                    target=target,
                    source_metadata={
                        "kind": "public_holidays",
                        "dataset_id": config.public_dataset_id,
                        "publisher": config.public_publisher,
                        "source_page": config.public_source_page,
                        "license": config.public_license,
                        "year": year,
                    },
                    validator=_validate_public_json,
                    client=client,
                )
            )
        results.append(
            _download_source(
                config,
                url=config.school_export_url,
                target=config.raw_directory / config.school_raw_filename,
                source_metadata={
                    "kind": "school_holidays",
                    "dataset_id": config.school_dataset_id,
                    "publisher": config.school_publisher,
                    "source_page": config.school_source_page,
                    "license": config.school_license,
                    "export_timezone": "UTC",
                },
                validator=_validate_school_json,
                client=client,
            )
        )
        for document in config.archive_documents:
            results.append(
                _download_source(
                    config,
                    url=document.url,
                    target=config.raw_directory / document.filename,
                    source_metadata={
                        "kind": "school_holiday_archive",
                        "dataset_id": document.document_id,
                        "publisher": document.publisher,
                        "source_page": document.source_page,
                    },
                    validator=_validate_pdf,
                    client=client,
                )
            )
    return results


def _verified_content(path: Path, validator: Callable[[bytes], int | None]) -> bytes:
    metadata_path = _metadata_path(path)
    if not path.exists() or not metadata_path.exists():
        raise CalendarValidationError(f"Missing raw calendar source or sidecar: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("sha256") != sha256_file(path):
        raise CalendarValidationError(f"Checksum mismatch: {path}")
    content = path.read_bytes()
    validator(content)
    return content


def _local_midnight(value: Any, timezone: str, *, field: str) -> date:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise CalendarValidationError(f"School {field} must be timezone-aware: {value}")
    local = timestamp.tz_convert(timezone)
    if any((local.hour, local.minute, local.second, local.microsecond, local.nanosecond)):
        raise CalendarValidationError(f"School {field} is not local midnight: {value}")
    return local.date()


def school_intervals_from_records(
    records: list[dict[str, Any]], config: CalendarConfig
) -> tuple[list[SchoolInterval], dict[str, int]]:
    """Reduce academy rows to zone intervals using pupil and universal populations."""

    frame = pd.DataFrame(records)
    missing = sorted(REQUIRED_SCHOOL_FIELDS - set(frame.columns))
    if missing:
        raise CalendarValidationError(f"School export is missing columns: {missing}")
    metropolitan = frame[frame["zones"].isin(config.zones)].copy()
    selected = metropolitan[metropolitan["population"].isin(config.included_populations)].copy()
    if selected.empty:
        raise CalendarValidationError("No metropolitan pupil school-holiday rows were selected")

    identity = ["zones", "annee_scolaire", "description", "population"]
    variants = selected.groupby(identity, dropna=False).agg(
        start_variants=("start_date", "nunique"), end_variants=("end_date", "nunique")
    )
    inconsistent = variants[variants["start_variants"].ne(1) | variants["end_variants"].ne(1)]
    if not inconsistent.empty:
        raise CalendarValidationError(
            "Academies within a school zone disagree on an interval: "
            f"{inconsistent.index.tolist()[:5]}"
        )

    intervals: set[SchoolInterval] = set(config.archive_intervals)
    selected_interval_rows = selected.drop_duplicates(
        ["zones", "description", "population", "start_date", "end_date"]
    )
    for row in selected_interval_rows.itertuples(index=False):
        start = _local_midnight(row.start_date, config.timezone, field="start_date")
        end_exclusive = _local_midnight(row.end_date, config.timezone, field="end_date")
        if start >= config.end_local_exclusive or end_exclusive <= config.start_local:
            continue
        if start >= end_exclusive:
            raise CalendarValidationError(f"Empty school interval: {row}")
        intervals.add(
            SchoolInterval(
                zone=str(row.zones),
                name=str(row.description),
                start=start,
                end_exclusive=end_exclusive,
                source_id=config.school_dataset_id,
            )
        )
    relevant = sorted(
        (
            interval
            for interval in intervals
            if interval.start < config.end_local_exclusive
            and interval.end_exclusive > config.start_local
        ),
        key=lambda item: (item.start, item.zone, item.name),
    )
    counts = {
        "raw_export_records": len(frame),
        "metropolitan_academy_records": len(metropolitan),
        "selected_pupil_or_universal_academy_records": len(selected),
        "teacher_or_other_metropolitan_records_excluded": len(metropolitan) - len(selected),
        "canonical_zone_intervals": len(relevant),
        "archived_zone_intervals": len(config.archive_intervals),
    }
    return relevant, counts


def build_calendar_day(
    *,
    start_local: date,
    end_local_exclusive: date,
    public_holidays: dict[date, str],
    school_intervals: list[SchoolInterval],
    zones: tuple[str, ...] = ("Zone A", "Zone B", "Zone C"),
) -> pd.DataFrame:
    """Build one complete row per French civil date."""

    dates = [
        timestamp.date()
        for timestamp in pd.date_range(start_local, end_local_exclusive, inclusive="left")
    ]
    frame = pd.DataFrame({"date_local": dates})
    frame["public_holiday_name"] = frame["date_local"].map(public_holidays)
    frame["is_public_holiday"] = frame["public_holiday_name"].notna()
    for zone in zones:
        suffix = zone[-1].lower()
        holiday_dates: set[date] = set()
        for interval in school_intervals:
            if interval.zone != zone:
                continue
            clipped_start = max(interval.start, start_local)
            clipped_end = min(interval.end_exclusive, end_local_exclusive)
            holiday_dates.update(
                timestamp.date()
                for timestamp in pd.date_range(clipped_start, clipped_end, inclusive="left")
            )
        frame[f"is_school_holiday_zone_{suffix}"] = frame["date_local"].isin(holiday_dates)
    if frame["date_local"].duplicated().any():
        raise CalendarValidationError("Canonical local dates are not unique")
    expected = (end_local_exclusive - start_local).days
    if len(frame) != expected or len(frame) == 0:
        raise CalendarValidationError("Canonical local-date grid is incomplete")
    return frame


def build_calendar_archive(config: CalendarConfig) -> CalendarBuild:
    """Read checksum-verified sources and build the canonical daily calendar."""

    public_holidays: dict[date, str] = {}
    public_by_year: dict[str, int] = {}
    final_local_year = (config.end_local_exclusive - timedelta(days=1)).year
    for year in range(config.start_local.year, final_local_year + 1):
        path = config.raw_directory / f"public_holidays_metropole_{year}.json"
        payload = json.loads(_verified_content(path, _validate_public_json))
        public_by_year[str(year)] = len(payload)
        for raw_date, name in payload.items():
            holiday_date = date.fromisoformat(raw_date)
            if holiday_date.year != year:
                raise CalendarValidationError(f"Public holiday is in the wrong year: {raw_date}")
            if holiday_date in public_holidays:
                raise CalendarValidationError(f"Duplicate public holiday date: {raw_date}")
            public_holidays[holiday_date] = str(name)

    school_path = config.raw_directory / config.school_raw_filename
    school_records = json.loads(_verified_content(school_path, _validate_school_json))
    for document in config.archive_documents:
        _verified_content(config.raw_directory / document.filename, _validate_pdf)
    school_intervals, school_counts = school_intervals_from_records(school_records, config)
    found_zones = {item.zone for item in school_intervals}
    if found_zones != set(config.zones):
        raise CalendarValidationError(f"School source does not cover zones: {config.zones}")
    calendar_day = build_calendar_day(
        start_local=config.start_local,
        end_local_exclusive=config.end_local_exclusive,
        public_holidays=public_holidays,
        school_intervals=school_intervals,
        zones=config.zones,
    )
    zone_columns = [f"is_school_holiday_zone_{zone[-1].lower()}" for zone in config.zones]
    quality: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "period": {
            "start_local_inclusive": config.start_local.isoformat(),
            "end_local_exclusive": config.end_local_exclusive.isoformat(),
            "timezone": config.timezone,
            "expected_day_count": (config.end_local_exclusive - config.start_local).days,
        },
        "canonical_day_rows": len(calendar_day),
        "duplicate_local_dates": int(calendar_day["date_local"].duplicated().sum()),
        "missing_expected_local_dates": int(
            (config.end_local_exclusive - config.start_local).days - len(calendar_day)
        ),
        "public_holidays": {
            "dataset_id": config.public_dataset_id,
            "day_count": int(calendar_day["is_public_holiday"].sum()),
            "yearly_source_count": public_by_year,
        },
        "school_holidays": {
            "dataset_id": config.school_dataset_id,
            **school_counts,
            "day_count_by_zone": {
                zone: int(calendar_day[column].sum())
                for zone, column in zip(config.zones, zone_columns, strict=True)
            },
            "all_three_zones_holiday_days": int(calendar_day[zone_columns].all(axis=1).sum()),
            "interval_semantics": (
                "source UTC instants must convert to Europe/Paris midnight; local start is "
                "inclusive and the morning return date is exclusive"
            ),
            "population_policy": (
                "include universal '-' and pupil 'Élèves' rows; exclude teacher-only rows"
            ),
            "archive_transcription_source_ids": sorted(
                {item.source_id for item in config.archive_intervals}
            ),
        },
        "checksums_verified": True,
        "imputation_performed": False,
        "join_policy": (
            "convert each target ts_utc to Europe/Paris, take its civil date, then join "
            "calendar_day.date_local"
        ),
    }
    return CalendarBuild(calendar_day=calendar_day, quality=quality)


def write_calendar_archive(
    build: CalendarBuild,
    *,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    report_directory: Path = DEFAULT_REPORT_DIRECTORY,
) -> dict[str, str]:
    """Write the canonical calendar and quality report."""

    output_directory.mkdir(parents=True, exist_ok=True)
    report_directory.mkdir(parents=True, exist_ok=True)
    calendar_path = output_directory / "calendar_day.parquet"
    quality_path = report_directory / "calendar_data_quality.json"
    build.calendar_day.to_parquet(calendar_path, index=False)
    write_json_atomic(build.quality, quality_path)
    return {"calendar_path": str(calendar_path), "quality_path": str(quality_path)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download", help="Download immutable official calendar sources")
    build = subparsers.add_parser("build", help="Build the canonical French civil calendar")
    build.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    build.add_argument("--report-directory", type=Path, default=DEFAULT_REPORT_DIRECTORY)
    postgres = subparsers.add_parser(
        "load-postgres", help="Load the canonical calendar Parquet into PostgreSQL"
    )
    postgres.add_argument("--input-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    postgres.add_argument("--database-url-env", default="POWERCAST_DATABASE_URL")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = CalendarConfig.from_yaml(args.config)
    if args.command == "download":
        results = download_calendar_sources(config)
        for result in results:
            print(json.dumps(result.__dict__, ensure_ascii=False), flush=True)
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
        from powercast.data.calendar_postgres import load_calendar_to_postgres

        with psycopg.connect(database_url) as connection:
            count = load_calendar_to_postgres(
                connection,
                pd.read_parquet(args.input_directory / "calendar_day.parquet"),
            )
        print(json.dumps({"table": "calendar_day", "rows": count}, indent=2))
        return
    build = build_calendar_archive(config)
    paths = write_calendar_archive(
        build,
        output_directory=args.output_directory,
        report_directory=args.report_directory,
    )
    print(json.dumps({"paths": paths, "quality": build.quality}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
