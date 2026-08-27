"""Download and validate national RTE éCO2mix consumption data from ODRÉ."""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic

DEFAULT_CONFIG_PATH = Path("configs/rte.yaml")
REQUIRED_FIELDS = (
    "perimetre",
    "nature",
    "date_heure",
    "consommation",
    "prevision_j1",
    "prevision_j",
)


class RTEValidationError(ValueError):
    """Raised when an RTE extract violates the expected source contract."""


@dataclass(frozen=True)
class RTEConfig:
    """Version-controlled source and download configuration."""

    dataset_id: str
    publisher: str
    source_page: str
    catalog_url: str
    export_url: str
    fields: tuple[str, ...]
    raw_directory: Path
    default_start: date
    default_end_exclusive: date
    timeout_seconds: float

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG_PATH) -> "RTEConfig":
        """Load and validate the RTE YAML configuration."""

        if not path.exists():
            raise FileNotFoundError(f"RTE configuration not found: {path}")
        with path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        try:
            dataset = payload["dataset"]
            ingestion = payload["ingestion"]
            config = cls(
                dataset_id=str(dataset["id"]),
                publisher=str(dataset["publisher"]),
                source_page=str(dataset["source_page"]),
                catalog_url=str(dataset["catalog_url"]),
                export_url=str(dataset["export_url"]),
                fields=tuple(dataset["fields"]),
                raw_directory=Path(ingestion["raw_directory"]),
                default_start=date.fromisoformat(str(ingestion["default_start"])),
                default_end_exclusive=date.fromisoformat(str(ingestion["default_end_exclusive"])),
                timeout_seconds=float(ingestion["timeout_seconds"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid RTE configuration: {path}") from error
        missing = sorted(set(REQUIRED_FIELDS) - set(config.fields))
        if missing:
            raise ValueError(f"RTE configuration is missing fields: {missing}")
        return config


@dataclass(frozen=True)
class ValidationReport:
    """Summary of a validated raw extract."""

    path: str
    record_count: int
    realized_load_count: int
    first_timestamp: str
    last_timestamp: str
    source_statuses: tuple[str, ...]


@dataclass(frozen=True)
class DownloadResult:
    """Files and validation summary produced by one source request."""

    data_path: str
    metadata_path: str
    skipped_existing: bool
    validation: ValidationReport


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected an ISO date such as 2024-01-01") from error


def _validate_period(start: date, end_exclusive: date) -> None:
    if start >= end_exclusive:
        raise ValueError("start must be earlier than the exclusive end date")


def month_ranges(start: date, end_exclusive: date) -> list[tuple[date, date]]:
    """Split a half-open date range at calendar-month boundaries."""

    _validate_period(start, end_exclusive)
    ranges: list[tuple[date, date]] = []
    cursor = start
    while cursor < end_exclusive:
        next_month = (
            date(cursor.year + 1, 1, 1)
            if cursor.month == 12
            else date(cursor.year, cursor.month + 1, 1)
        )
        chunk_end = min(next_month, end_exclusive)
        ranges.append((cursor, chunk_end))
        cursor = chunk_end
    return ranges


def export_parameters(config: RTEConfig, start: date, end_exclusive: date) -> dict[str, str]:
    """Build a UTC, half-open ODRÉ export query."""

    _validate_period(start, end_exclusive)
    lower = f"{start.isoformat()}T00:00:00Z"
    upper = f"{end_exclusive.isoformat()}T00:00:00Z"
    return {
        "select": ",".join(config.fields),
        "where": f"date_heure >= '{lower}' and date_heure < '{upper}'",
        "order_by": "date_heure",
        "use_labels": "false",
        "delimiter": ",",
        "timezone": "UTC",
    }


def extract_filename(config: RTEConfig, start: date, end_exclusive: date) -> str:
    """Return a deterministic filename for one half-open source query."""

    return f"{config.dataset_id}_{start.strftime('%Y%m%d')}_{end_exclusive.strftime('%Y%m%d')}.csv"


def read_raw_extract(path: Path) -> pd.DataFrame:
    """Read a raw ODRÉ CSV without changing source values."""

    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except (OSError, UnicodeError, pd.errors.ParserError) as error:
        raise RTEValidationError(f"Cannot parse RTE CSV: {path}") from error


def validate_raw_extract(path: Path) -> ValidationReport:
    """Validate source schema, timestamps, national scope, and realized load cadence."""

    frame = read_raw_extract(path)
    missing = sorted(set(REQUIRED_FIELDS) - set(frame.columns))
    if missing:
        raise RTEValidationError(f"Missing RTE source columns: {missing}")
    if frame.empty:
        raise RTEValidationError("RTE extract contains no records")
    if not frame["perimetre"].eq("France").all():
        raise RTEValidationError("RTE extract contains a non-France perimeter")
    if frame["nature"].isna().any():
        raise RTEValidationError("RTE extract contains missing source status")

    timestamps = pd.to_datetime(frame["date_heure"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise RTEValidationError("RTE extract contains invalid timestamps")
    if timestamps.duplicated().any():
        raise RTEValidationError("RTE extract contains duplicate timestamps")
    if not timestamps.is_monotonic_increasing:
        raise RTEValidationError("RTE extract is not ordered by timestamp")
    unexpected_minutes = sorted(set(timestamps.dt.minute) - {0, 15, 30, 45})
    if unexpected_minutes:
        raise RTEValidationError(f"Unexpected quarter-hour minutes: {unexpected_minutes}")

    consumption = pd.to_numeric(frame["consommation"], errors="coerce")
    realized = consumption.notna()
    if not realized.any():
        raise RTEValidationError("RTE extract contains no realized consumption")
    if consumption.loc[realized].lt(0).any():
        raise RTEValidationError("RTE extract contains negative realized consumption")
    realized_minutes = set(timestamps.loc[realized].dt.minute)
    if not realized_minutes.issubset({0, 30}):
        raise RTEValidationError("Realized consumption is not restricted to half hours")

    return ValidationReport(
        path=str(path),
        record_count=len(frame),
        realized_load_count=int(realized.sum()),
        first_timestamp=timestamps.iloc[0].isoformat(),
        last_timestamp=timestamps.iloc[-1].isoformat(),
        source_statuses=tuple(sorted(frame["nature"].unique())),
    )


def normalized_load_frame(path: Path) -> pd.DataFrame:
    """Return canonical half-hour target rows from a validated raw extract."""

    validate_raw_extract(path)
    frame = read_raw_extract(path)
    frame["date_heure"] = pd.to_datetime(frame["date_heure"], utc=True)
    frame["consommation"] = pd.to_numeric(frame["consommation"], errors="coerce")
    realized = frame["consommation"].notna() & frame["date_heure"].dt.minute.isin([0, 30])
    selected = frame.loc[
        realized,
        ["date_heure", "consommation", "prevision_j1", "prevision_j", "nature"],
    ].copy()
    selected = selected.rename(
        columns={
            "date_heure": "observed_at",
            "consommation": "consumption_mw",
            "prevision_j1": "rte_forecast_d1_mw",
            "prevision_j": "rte_forecast_d0_mw",
            "nature": "source_status",
        }
    )
    selected["source_file"] = path.name
    return selected.reset_index(drop=True)


def download_extract(
    config: RTEConfig,
    start: date,
    end_exclusive: date,
    *,
    client: httpx.Client | None = None,
) -> DownloadResult:
    """Download, validate, checksum, and record one immutable CSV extract."""

    _validate_period(start, end_exclusive)
    config.raw_directory.mkdir(parents=True, exist_ok=True)
    target = config.raw_directory / extract_filename(config, start, end_exclusive)
    metadata_path = target.with_suffix(".metadata.json")
    if target.exists():
        if not metadata_path.exists():
            raise FileExistsError(f"Raw file exists without metadata sidecar: {target}")
        report = validate_raw_extract(target)
        return DownloadResult(str(target), str(metadata_path), True, report)

    temporary = target.with_suffix(target.suffix + ".part")
    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=config.timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "powercast/0.1 RTE ingestion"},
    )
    try:
        with active_client.stream(
            "GET", config.export_url, params=export_parameters(config, start, end_exclusive)
        ) as response:
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "csv" not in content_type and "octet-stream" not in content_type:
                raise RTEValidationError(f"Unexpected RTE response content type: {content_type}")
            with temporary.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
        report = validate_raw_extract(temporary)
        temporary.replace(target)
        report = ValidationReport(**{**asdict(report), "path": str(target)})
        downloaded_at = datetime.now(UTC).isoformat()
        metadata: dict[str, Any] = {
            "dataset_id": config.dataset_id,
            "publisher": config.publisher,
            "source_page": config.source_page,
            "export_url": config.export_url,
            "query": export_parameters(config, start, end_exclusive),
            "requested_start": start.isoformat(),
            "requested_end_exclusive": end_exclusive.isoformat(),
            "downloaded_at": downloaded_at,
            "data_path": str(target),
            "size_bytes": target.stat().st_size,
            "sha256": sha256_file(target),
            "validation": asdict(report),
        }
        write_json_atomic(metadata, metadata_path)
        return DownloadResult(str(target), str(metadata_path), False, report)
    finally:
        temporary.unlink(missing_ok=True)
        if owns_client:
            active_client.close()


def _print_result(result: DownloadResult | ValidationReport) -> None:
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser("download", help="Download immutable CSV extracts")
    download.add_argument("--start", type=_parse_date)
    download.add_argument("--end", type=_parse_date, help="Exclusive ISO end date")
    download.add_argument("--monthly", action="store_true", help="Split at month boundaries")

    validate = subparsers.add_parser("validate", help="Validate one downloaded CSV")
    validate.add_argument("path", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the RTE download or validation command."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        _print_result(validate_raw_extract(args.path))
        return

    config = RTEConfig.from_yaml(args.config)
    start = args.start or config.default_start
    end_exclusive = args.end or config.default_end_exclusive
    ranges = month_ranges(start, end_exclusive) if args.monthly else [(start, end_exclusive)]
    with httpx.Client(
        timeout=config.timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "powercast/0.1 RTE ingestion"},
    ) as client:
        for range_start, range_end in ranges:
            _print_result(download_extract(config, range_start, range_end, client=client))


if __name__ == "__main__":
    main()
