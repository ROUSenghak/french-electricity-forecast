"""Download and validate national RTE éCO2mix consumption data from ODRÉ."""

import argparse
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic

DEFAULT_CONFIG_PATH = Path("configs/rte.yaml")
DEFAULT_BUILD_DIRECTORY = Path("artifacts/rte")
DEFAULT_REPORT_DIRECTORY = Path("reports")
PARIS_TIMEZONE = ZoneInfo("Europe/Paris")
DEFAULT_START_UTC = pd.Timestamp("2016-01-01T00:00:00Z")
DEFAULT_END_UTC = pd.Timestamp("2025-01-01T00:00:00Z")
REQUIRED_FIELDS = (
    "perimetre",
    "nature",
    "date_heure",
    "consommation",
    "prevision_j1",
    "prevision_j",
)
SOURCE_STATUS_TO_TARGET_QUALITY = {
    "Données définitives": "definitive",
    "Données consolidées": "consolidated",
}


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
    max_attempts: int
    retry_backoff_seconds: float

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
                max_attempts=int(ingestion["max_attempts"]),
                retry_backoff_seconds=float(ingestion["retry_backoff_seconds"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid RTE configuration: {path}") from error
        missing = sorted(set(REQUIRED_FIELDS) - set(config.fields))
        if missing:
            raise ValueError(f"RTE configuration is missing fields: {missing}")
        if config.max_attempts < 1:
            raise ValueError("RTE max_attempts must be at least 1")
        if config.retry_backoff_seconds < 0:
            raise ValueError("RTE retry_backoff_seconds cannot be negative")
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
    column_count: int
    columns: tuple[str, ...]
    duplicate_timestamp_count: int
    missing_quarter_hour_count: int
    local_time_mismatch_count: int | None


@dataclass(frozen=True)
class DownloadResult:
    """Files and validation summary produced by one source request."""

    data_path: str
    metadata_path: str
    skipped_existing: bool
    validation: ValidationReport


@dataclass
class NormalizationResult:
    """Canonical realized rows and source rows that cannot represent real instants."""

    normalized: pd.DataFrame
    quarantined: pd.DataFrame


@dataclass
class RTEArchiveBuild:
    """Canonical RTE tables and inspectable data-quality evidence."""

    half_hour: pd.DataFrame
    hourly: pd.DataFrame
    quarantined: pd.DataFrame
    diagnostics: pd.DataFrame
    quality: dict[str, Any]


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


def _utc_timestamp(value: str | pd.Timestamp, *, name: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _source_local_mismatch(frame: pd.DataFrame, timestamps: pd.Series) -> pd.Series:
    """Find source wall-clock labels that disagree with the supplied instant."""

    required = {"date", "heure"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise RTEValidationError(
            f"Cannot validate RTE local-time provenance; missing columns: {missing}"
        )
    if frame["date"].isna().any() or frame["heure"].isna().any():
        raise RTEValidationError("RTE extract contains missing local date/hour labels")
    local = timestamps.dt.tz_convert(PARIS_TIMEZONE)
    return frame["date"].astype(str).ne(local.dt.strftime("%Y-%m-%d")) | frame["heure"].astype(
        str
    ).ne(local.dt.strftime("%H:%M"))


def _normalization_columns(frame: pd.DataFrame, timestamps: pd.Series, path: Path) -> pd.DataFrame:
    consumption = pd.to_numeric(frame["consommation"], errors="coerce")
    realized = consumption.notna()
    selected = pd.DataFrame(
        {
            "ts_utc": timestamps.loc[realized],
            "load_mw": consumption.loc[realized].astype(float),
            "source_status": frame.loc[realized, "nature"].astype(str),
            "source_date": frame.loc[realized, "date"].astype(str),
            "source_hour": frame.loc[realized, "heure"].astype(str),
            "source_datetime": frame.loc[realized, "date_heure"].astype(str),
            "source_file": path.name,
        }
    )
    return selected.sort_values("ts_utc", kind="stable").reset_index(drop=True)


def normalize_load_records(frame: pd.DataFrame, *, source_path: Path) -> NormalizationResult:
    """Normalize realized load while explicitly quarantining impossible local labels.

    ``date_heure`` is the candidate instant. A record is accepted only when converting that
    instant to Europe/Paris reproduces the source ``date`` and ``heure`` labels. This rejects
    the source's nonexistent March 02:xx rows without guessing a replacement timestamp.
    """

    missing = sorted(set(REQUIRED_FIELDS) - set(frame.columns))
    if missing:
        raise RTEValidationError(f"Missing RTE source columns: {missing}")
    timestamps = pd.to_datetime(frame["date_heure"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise RTEValidationError("RTE extract contains invalid timestamps")
    mismatch = _source_local_mismatch(frame, timestamps)

    quarantined = frame.loc[
        mismatch,
        ["date", "heure", "date_heure", "consommation", "nature"],
    ].copy()
    quarantined = quarantined.rename(
        columns={
            "date": "source_date",
            "heure": "source_hour",
            "date_heure": "source_datetime",
            "consommation": "load_mw",
            "nature": "source_status",
        }
    )
    quarantined["candidate_ts_utc"] = timestamps.loc[mismatch]
    quarantined["source_file"] = source_path.name
    quarantined["reason"] = "source_local_time_does_not_round_trip"
    quarantined = quarantined.reset_index(drop=True)

    accepted = frame.loc[~mismatch].copy()
    accepted_timestamps = timestamps.loc[~mismatch]
    normalized = _normalization_columns(accepted, accepted_timestamps, source_path)
    duplicated = normalized["ts_utc"].duplicated(keep=False)
    if duplicated.any():
        duplicate_values = normalized.loc[duplicated, "ts_utc"].astype(str).unique().tolist()
        raise RTEValidationError(
            f"Accepted RTE rows still contain duplicate UTC instants: {duplicate_values[:4]}"
        )
    return NormalizationResult(normalized=normalized, quarantined=quarantined)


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

    expected = pd.date_range(timestamps.iloc[0], timestamps.iloc[-1], freq="15min")
    unique_timestamps = pd.DatetimeIndex(timestamps.unique())
    local_time_mismatch_count = (
        int(_source_local_mismatch(frame, timestamps).sum())
        if {"date", "heure"}.issubset(frame.columns)
        else None
    )

    return ValidationReport(
        path=str(path),
        record_count=len(frame),
        realized_load_count=int(realized.sum()),
        first_timestamp=timestamps.iloc[0].isoformat(),
        last_timestamp=timestamps.iloc[-1].isoformat(),
        source_statuses=tuple(sorted(frame["nature"].unique())),
        column_count=len(frame.columns),
        columns=tuple(frame.columns),
        duplicate_timestamp_count=int(timestamps.duplicated().sum()),
        missing_quarter_hour_count=len(expected.difference(unique_timestamps)),
        local_time_mismatch_count=local_time_mismatch_count,
    )


def normalized_load_frame(path: Path) -> pd.DataFrame:
    """Return canonical half-hour target rows from a validated raw extract."""

    validate_raw_extract(path)
    result = normalize_load_records(read_raw_extract(path), source_path=path)
    if not result.quarantined.empty:
        raise RTEValidationError(
            "Cannot normalize an extract with source local times that do not map to real instants"
        )
    return result.normalized


def aggregate_hourly_load(
    half_hour: pd.DataFrame,
    *,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
) -> pd.DataFrame:
    """Aggregate realized half-hours into strict elapsed UTC-hour bins."""

    required = {"ts_utc", "load_mw", "source_status"}
    missing_columns = sorted(required - set(half_hour.columns))
    if missing_columns:
        raise RTEValidationError(f"Half-hour frame is missing columns: {missing_columns}")
    start = _utc_timestamp(start_utc, name="start_utc")
    end = _utc_timestamp(end_utc, name="end_utc")
    if start >= end:
        raise ValueError("start_utc must be earlier than end_utc")

    timestamps = pd.to_datetime(half_hour["ts_utc"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise RTEValidationError("Half-hour frame contains invalid UTC timestamps")
    if timestamps.duplicated().any():
        raise RTEValidationError("Half-hour frame contains duplicate UTC timestamps")
    unexpected_minutes = sorted(set(timestamps.dt.minute) - {0, 30})
    if unexpected_minutes:
        raise RTEValidationError(f"Unexpected half-hour minutes: {unexpected_minutes}")
    outside = (timestamps < start) | (timestamps >= end)
    if outside.any():
        raise RTEValidationError("Half-hour frame contains timestamps outside the requested period")

    working = half_hour.assign(
        ts_utc=timestamps,
        load_mw=pd.to_numeric(half_hour["load_mw"], errors="coerce"),
        source_status=half_hour["source_status"].astype("string"),
    )
    if working["load_mw"].isna().any():
        raise RTEValidationError("Canonical half-hour observations contain missing load values")
    if working["source_status"].isna().any():
        raise RTEValidationError("Canonical half-hour observations contain missing source status")
    unknown_statuses = sorted(
        set(working["source_status"].astype(str)) - set(SOURCE_STATUS_TO_TARGET_QUALITY)
    )
    if unknown_statuses:
        raise RTEValidationError(f"Unsupported RTE source statuses: {unknown_statuses}")

    hour_key = working["ts_utc"].dt.floor("h")
    grouped = working.groupby(hour_key, sort=True)["load_mw"].agg(
        load_mw="mean", observation_count="count"
    )
    status_sets = working.groupby(hour_key, sort=True)["source_status"].agg(
        lambda statuses: frozenset(statuses.astype(str))
    )
    grouped["target_quality_status"] = status_sets.map(
        lambda statuses: (
            SOURCE_STATUS_TO_TARGET_QUALITY[next(iter(statuses))] if len(statuses) == 1 else "mixed"
        )
    )
    expected_hours = pd.date_range(start, end, freq="h", inclusive="left", name="ts_utc")
    hourly = grouped.reindex(expected_hours).reset_index()
    hourly["observation_count"] = hourly["observation_count"].fillna(0).astype("int16")
    hourly.loc[hourly["observation_count"].ne(2), "load_mw"] = float("nan")
    hourly.loc[hourly["observation_count"].eq(0), "target_quality_status"] = "missing"
    hourly.loc[hourly["observation_count"].eq(1), "target_quality_status"] = "incomplete"
    return hourly


def _next_month(value: date) -> date:
    return date(value.year + 1, 1, 1) if value.month == 12 else date(value.year, value.month + 1, 1)


def _extract_period(path: Path) -> tuple[date, date]:
    match = re.fullmatch(r"eco2mix-national-cons-def_(\d{8})_(\d{8})\.csv", path.name)
    if match is None:
        raise RTEValidationError(f"Unexpected RTE extract filename: {path.name}")
    return (
        datetime.strptime(match.group(1), "%Y%m%d").date(),
        datetime.strptime(match.group(2), "%Y%m%d").date(),
    )


def monthly_extract_paths(raw_directory: Path) -> list[Path]:
    """Return checksum-verified monthly extracts, excluding smoke extracts."""

    paths: list[Path] = []
    for path in sorted(raw_directory.glob("*.csv")):
        if re.fullmatch(r"eco2mix-national-cons-def_(\d{8})_(\d{8})\.csv", path.name) is None:
            continue
        start, end = _extract_period(path)
        if start.day != 1 or end != _next_month(start):
            continue
        metadata_path = path.with_suffix(".metadata.json")
        if not metadata_path.exists():
            raise RTEValidationError(f"Raw file has no metadata sidecar: {path}")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RTEValidationError(f"Cannot read metadata sidecar: {metadata_path}") from error
        if metadata.get("sha256") != sha256_file(path):
            raise RTEValidationError(f"Checksum mismatch for raw file: {path}")
        paths.append(path)
    if not paths:
        raise RTEValidationError(f"No monthly RTE extracts found in {raw_directory}")
    return paths


def _paris_transitions(year: int) -> list[tuple[pd.Timestamp, str]]:
    hours = pd.date_range(
        pd.Timestamp(year=year, month=1, day=1, tz="UTC"),
        pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC"),
        freq="h",
        inclusive="left",
    )
    offsets = [timestamp.tz_convert(PARIS_TIMEZONE).utcoffset() for timestamp in hours]
    transitions: list[tuple[pd.Timestamp, str]] = []
    for index in range(1, len(hours)):
        if offsets[index] == offsets[index - 1]:
            continue
        kind = "spring" if offsets[index] > offsets[index - 1] else "autumn"
        transitions.append((hours[index], kind))
    return transitions


def _dst_quality(
    *,
    quarantined: pd.DataFrame,
    missing_half_hours: pd.DatetimeIndex,
    hourly: pd.DataFrame,
    start_year: int,
    end_year: int,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    missing = set(missing_half_hours)
    hourly_by_timestamp = hourly.set_index("ts_utc")["observation_count"]
    for year in range(start_year, end_year + 1):
        transitions = _paris_transitions(year)
        if len(transitions) != 2:
            raise RTEValidationError(f"Expected two Europe/Paris transitions in {year}")
        for transition, kind in transitions:
            local_date = transition.tz_convert(PARIS_TIMEZONE).strftime("%Y-%m-%d")
            if kind == "spring":
                local_quarantine = quarantined[
                    quarantined["source_date"].eq(local_date)
                    & quarantined["source_hour"].str.startswith("02:")
                ]
                missing_near_transition = sum(
                    timestamp in missing
                    for timestamp in pd.date_range(
                        transition - timedelta(hours=1),
                        transition + timedelta(minutes=30),
                        freq="30min",
                    )
                )
                result = {
                    "year": year,
                    "kind": kind,
                    "transition_utc": transition.isoformat(),
                    "local_date": local_date,
                    "quarantined_quarter_hour_rows": int(len(local_quarantine)),
                    "quarantined_realized_rows": int(local_quarantine["load_mw"].notna().sum()),
                    "missing_half_hours_near_transition": int(missing_near_transition),
                    "passed": len(local_quarantine) == 4
                    and int(local_quarantine["load_mw"].notna().sum()) == 2
                    and missing_near_transition == 0,
                }
            else:
                expected_missing = [
                    transition - timedelta(hours=1),
                    transition - timedelta(minutes=30),
                ]
                missing_count = sum(timestamp in missing for timestamp in expected_missing)
                incomplete_count = int(hourly_by_timestamp.loc[transition - timedelta(hours=1)])
                result = {
                    "year": year,
                    "kind": kind,
                    "transition_utc": transition.isoformat(),
                    "local_date": local_date,
                    "missing_half_hours_in_earlier_fold": int(missing_count),
                    "earlier_fold_hour_observation_count": incomplete_count,
                    "passed": missing_count == 2 and incomplete_count == 0,
                }
            checks.append(result)
    return checks


def _diagnostic_frame(
    raw: pd.DataFrame,
    quarantined: pd.DataFrame,
    missing_half_hours: pd.DatetimeIndex,
    *,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    transition_dates = {
        transition.tz_convert(PARIS_TIMEZONE).strftime("%Y-%m-%d")
        for year in range(start_year, end_year + 1)
        for transition, _ in _paris_transitions(year)
    }
    windows = raw[
        raw["date"].astype(str).isin(transition_dates)
        & raw["heure"].astype(str).between("00:00", "05:00")
    ].copy()
    parsed = pd.to_datetime(windows["date_heure"], utc=True)
    windows = pd.DataFrame(
        {
            "raw_date": windows["date"].astype(str),
            "raw_hour": windows["heure"].astype(str),
            "raw_datetime": windows["date_heure"].astype(str),
            "raw_offset": windows["date_heure"]
            .astype(str)
            .str.extract(r"([+-]\d\d:\d\d|Z)$", expand=False),
            "parsed_datetime": parsed.astype(str),
            "current_ts_utc": parsed.astype(str),
            "load_mw": pd.to_numeric(windows["consommation"], errors="coerce"),
            "source_file": windows["source_file"].astype(str),
            "issue": "transition_window_source_record",
        }
    )
    quarantine_keys = set(
        zip(
            quarantined["source_file"],
            quarantined["source_date"],
            quarantined["source_hour"],
            strict=True,
        )
    )
    keys = list(zip(windows["source_file"], windows["raw_date"], windows["raw_hour"], strict=True))
    windows.loc[[key in quarantine_keys for key in keys], "issue"] = (
        "quarantined_nonexistent_local_time"
    )
    missing_rows = pd.DataFrame(
        {
            "raw_date": None,
            "raw_hour": None,
            "raw_datetime": None,
            "raw_offset": None,
            "parsed_datetime": [timestamp.isoformat() for timestamp in missing_half_hours],
            "current_ts_utc": [timestamp.isoformat() for timestamp in missing_half_hours],
            "load_mw": float("nan"),
            "source_file": None,
            "issue": "missing_expected_half_hour_source_observation",
        }
    )
    return pd.concat([windows, missing_rows], ignore_index=True)


def build_rte_archive(
    raw_directory: Path,
    *,
    start_utc: str | pd.Timestamp = DEFAULT_START_UTC,
    end_utc: str | pd.Timestamp = DEFAULT_END_UTC,
) -> RTEArchiveBuild:
    """Build canonical half-hour/hourly tables and an archive-level quality report."""

    start = _utc_timestamp(start_utc, name="start_utc")
    end = _utc_timestamp(end_utc, name="end_utc")
    if start >= end:
        raise ValueError("start_utc must be earlier than end_utc")
    available_paths = monthly_extract_paths(raw_directory)
    expected_periods = month_ranges(start.date(), end.date())
    path_by_period = {_extract_period(path): path for path in available_paths}
    missing_periods = [period for period in expected_periods if period not in path_by_period]
    if missing_periods:
        raise RTEValidationError(f"Missing monthly RTE extracts: {missing_periods}")
    paths = [path_by_period[period] for period in expected_periods]

    raw_frames: list[pd.DataFrame] = []
    normalized_frames: list[pd.DataFrame] = []
    quarantined_frames: list[pd.DataFrame] = []
    validation_reports: list[ValidationReport] = []
    for path in paths:
        validation_reports.append(validate_raw_extract(path))
        frame = read_raw_extract(path)
        frame["source_file"] = path.name
        raw_frames.append(frame)
        result = normalize_load_records(frame, source_path=path)
        normalized_frames.append(result.normalized)
        quarantined_frames.append(result.quarantined)

    raw = pd.concat(raw_frames, ignore_index=True)
    half_hour = pd.concat(normalized_frames, ignore_index=True).sort_values("ts_utc", kind="stable")
    half_hour = half_hour.reset_index(drop=True)
    quarantined = pd.concat(quarantined_frames, ignore_index=True)
    candidate_timestamps = pd.to_datetime(raw["date_heure"], utc=True, errors="coerce")
    if candidate_timestamps.isna().any():
        raise RTEValidationError("Archive contains invalid source timestamps")
    if ((candidate_timestamps < start) | (candidate_timestamps >= end)).any():
        raise RTEValidationError("Archive contains candidate timestamps outside the UTC period")
    if half_hour["ts_utc"].duplicated().any():
        raise RTEValidationError("Canonical archive contains duplicate half-hour UTC timestamps")
    if ((half_hour["ts_utc"] < start) | (half_hour["ts_utc"] >= end)).any():
        raise RTEValidationError("Canonical archive contains timestamps outside the UTC period")

    expected_quarters = pd.date_range(start, end, freq="15min", inclusive="left")
    raw_unique_timestamps = pd.DatetimeIndex(candidate_timestamps.unique())
    raw_missing_quarters = expected_quarters.difference(raw_unique_timestamps)
    expected_half_hours = pd.date_range(start, end, freq="30min", inclusive="left")
    canonical_timestamps = pd.DatetimeIndex(half_hour["ts_utc"])
    missing_half_hours = expected_half_hours.difference(canonical_timestamps)
    unexpected_half_hours = canonical_timestamps.difference(expected_half_hours)
    if len(unexpected_half_hours):
        raise RTEValidationError(
            "Canonical archive contains unexpected timestamps: "
            f"{unexpected_half_hours[:4].tolist()}"
        )

    hourly = aggregate_hourly_load(half_hour, start_utc=start, end_utc=end)
    spacing_minutes = half_hour["ts_utc"].diff().dropna().dt.total_seconds().div(60)
    start_year = start.year
    end_year = (end - timedelta(microseconds=1)).year
    dst_checks = _dst_quality(
        quarantined=quarantined,
        missing_half_hours=missing_half_hours,
        hourly=hourly,
        start_year=start_year,
        end_year=end_year,
    )
    if not all(check["passed"] for check in dst_checks):
        raise RTEValidationError("One or more annual DST quality checks failed")

    raw_local_2025_boundary = raw[raw["date"].astype(str).eq("2025-01-01")].copy()
    raw_local_2025_timestamps = pd.to_datetime(raw_local_2025_boundary["date_heure"], utc=True)
    local = half_hour["ts_utc"].dt.tz_convert(PARIS_TIMEZONE)
    canonical_local_2025 = half_hour[local.dt.strftime("%Y-%m-%d").eq("2025-01-01")]
    diagnostics = _diagnostic_frame(
        raw,
        quarantined,
        missing_half_hours,
        start_year=start_year,
        end_year=end_year,
    )
    source_statuses = sorted(raw["nature"].dropna().astype(str).unique().tolist())
    quality: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": {
            "dataset_id": "eco2mix-national-cons-def",
            "raw_directory": str(raw_directory),
            "monthly_file_count": len(paths),
            "schema_column_counts": sorted({report.column_count for report in validation_reports}),
            "source_statuses": source_statuses,
            "checksums_verified": True,
        },
        "period": {
            "start_utc_inclusive": start.isoformat(),
            "end_utc_exclusive": end.isoformat(),
            "half_hour_start_timestamp": half_hour["ts_utc"].min().isoformat(),
            "half_hour_end_timestamp": half_hour["ts_utc"].max().isoformat(),
            "hourly_start_timestamp": hourly["ts_utc"].min().isoformat(),
            "hourly_end_timestamp": hourly["ts_utc"].max().isoformat(),
        },
        "counts": {
            "raw_quarter_hour_rows": int(len(raw)),
            "raw_realized_load_rows": int(
                pd.to_numeric(raw["consommation"], errors="coerce").notna().sum()
            ),
            "quarantined_quarter_hour_rows": int(len(quarantined)),
            "quarantined_realized_rows": int(quarantined["load_mw"].notna().sum()),
            "realized_half_hour_observations": int(len(half_hour)),
            "canonical_hourly_rows": int(len(hourly)),
            "complete_hourly_rows": int(hourly["observation_count"].eq(2).sum()),
        },
        "timestamp_quality": {
            "raw_duplicate_utc_timestamps": int(candidate_timestamps.duplicated().sum()),
            "raw_missing_expected_quarter_hours": int(len(raw_missing_quarters)),
            "canonical_duplicate_utc_timestamps": int(half_hour["ts_utc"].duplicated().sum()),
            "missing_expected_half_hour_timestamps": int(len(missing_half_hours)),
            "missing_expected_half_hour_values": [
                timestamp.isoformat() for timestamp in missing_half_hours
            ],
            "missing_load_values_in_observations": int(half_hour["load_mw"].isna().sum()),
            "half_hour_spacing_minutes_distribution": {
                str(int(minutes)): int(rows)
                for minutes, rows in spacing_minutes.value_counts().sort_index().items()
            },
            "chronologically_sorted": bool(half_hour["ts_utc"].is_monotonic_increasing),
        },
        "hourly_quality": {
            "observation_count_2": int(hourly["observation_count"].eq(2).sum()),
            "observation_count_not_2": int(hourly["observation_count"].ne(2).sum()),
            "observation_count_distribution": {
                str(int(count)): int(rows)
                for count, rows in hourly["observation_count"].value_counts().sort_index().items()
            },
            "missing_hourly_load_values": int(hourly["load_mw"].isna().sum()),
            "target_quality_status_distribution": {
                str(status): int(rows)
                for status, rows in hourly["target_quality_status"]
                .value_counts()
                .sort_index()
                .items()
            },
            "non_definitive_observed_targets": [
                {
                    "ts_utc": row.ts_utc.isoformat(),
                    "load_mw": float(row.load_mw),
                    "target_quality_status": str(row.target_quality_status),
                }
                for row in hourly.loc[
                    hourly["load_mw"].notna() & hourly["target_quality_status"].ne("definitive")
                ].itertuples(index=False)
            ],
        },
        "dst_transition_checks": dst_checks,
        "boundary_checks": {
            "raw_local_2025_quarter_hour_rows": int(len(raw_local_2025_boundary)),
            "raw_local_2025_realized_rows": int(
                pd.to_numeric(raw_local_2025_boundary["consommation"], errors="coerce")
                .notna()
                .sum()
            ),
            "raw_local_2025_utc_timestamps": [
                timestamp.isoformat() for timestamp in raw_local_2025_timestamps
            ],
            "all_raw_local_2025_timestamps_inside_utc_period": bool(
                ((raw_local_2025_timestamps >= start) & (raw_local_2025_timestamps < end)).all()
            ),
            "canonical_local_2025_realized_rows_retained": int(len(canonical_local_2025)),
            "canonical_local_2025_hourly_quality_statuses": sorted(
                hourly.loc[
                    hourly["ts_utc"].dt.tz_convert(PARIS_TIMEZONE).dt.year.eq(2025),
                    "target_quality_status",
                ]
                .astype(str)
                .unique()
                .tolist()
            ),
        },
    }
    return RTEArchiveBuild(
        half_hour=half_hour,
        hourly=hourly,
        quarantined=quarantined,
        diagnostics=diagnostics,
        quality=quality,
    )


def write_rte_archive(
    build: RTEArchiveBuild,
    *,
    output_directory: Path = DEFAULT_BUILD_DIRECTORY,
    report_directory: Path = DEFAULT_REPORT_DIRECTORY,
) -> dict[str, str]:
    """Write reproducible derived tables and quality evidence outside the raw archive."""

    output_directory.mkdir(parents=True, exist_ok=True)
    report_directory.mkdir(parents=True, exist_ok=True)
    half_hour_path = output_directory / "rte_load_30m.parquet"
    hourly_path = output_directory / "load_hourly.parquet"
    quarantine_path = report_directory / "rte_quarantined_source_rows.csv"
    diagnostic_path = report_directory / "rte_dst_diagnostic.csv"
    quality_path = report_directory / "rte_data_quality.json"

    build.half_hour.to_parquet(half_hour_path, index=False)
    build.hourly.to_parquet(hourly_path, index=False)
    build.quarantined.to_csv(quarantine_path, index=False)
    build.diagnostics.to_csv(diagnostic_path, index=False)
    write_json_atomic(build.quality, quality_path)
    return {
        "half_hour_path": str(half_hour_path),
        "hourly_path": str(hourly_path),
        "quarantine_path": str(quarantine_path),
        "diagnostic_path": str(diagnostic_path),
        "quality_path": str(quality_path),
    }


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
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RTEValidationError(f"Cannot read metadata sidecar: {metadata_path}") from error
        recorded_checksum = metadata.get("sha256")
        actual_checksum = sha256_file(target)
        if recorded_checksum != actual_checksum:
            raise RTEValidationError(f"Checksum mismatch for existing raw file: {target}")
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
        for attempt in range(1, config.max_attempts + 1):
            temporary.unlink(missing_ok=True)
            try:
                with active_client.stream(
                    "GET", config.export_url, params=export_parameters(config, start, end_exclusive)
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "")
                    if "csv" not in content_type and "octet-stream" not in content_type:
                        raise RTEValidationError(
                            f"Unexpected RTE response content type: {content_type}"
                        )
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_bytes():
                            stream.write(chunk)
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                retryable = isinstance(error, httpx.TransportError) or (
                    error.response.status_code == 429 or error.response.status_code >= 500
                )
                if not retryable or attempt == config.max_attempts:
                    raise
                response = error.response if isinstance(error, httpx.HTTPStatusError) else None
                retry_after = response.headers.get("retry-after") if response else None
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else config.retry_backoff_seconds * 2 ** (attempt - 1)
                )
                time.sleep(delay)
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

    build = subparsers.add_parser(
        "build", help="Build canonical half-hour/hourly targets and quality evidence"
    )
    build.add_argument("--raw-directory", type=Path, default=Path("data/raw/rte"))
    build.add_argument("--output-directory", type=Path, default=DEFAULT_BUILD_DIRECTORY)
    build.add_argument("--report-directory", type=Path, default=DEFAULT_REPORT_DIRECTORY)
    build.add_argument("--start-utc", default=DEFAULT_START_UTC.isoformat())
    build.add_argument("--end-utc", default=DEFAULT_END_UTC.isoformat())

    postgres = subparsers.add_parser(
        "load-postgres", help="Load a previously built canonical hourly Parquet file"
    )
    postgres.add_argument(
        "--hourly-path",
        type=Path,
        default=DEFAULT_BUILD_DIRECTORY / "load_hourly.parquet",
    )
    postgres.add_argument("--database-url-env", default="POWERCAST_DATABASE_URL")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the RTE download or validation command."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "validate":
        _print_result(validate_raw_extract(args.path))
        return
    if args.command == "build":
        build = build_rte_archive(
            args.raw_directory,
            start_utc=args.start_utc,
            end_utc=args.end_utc,
        )
        paths = write_rte_archive(
            build,
            output_directory=args.output_directory,
            report_directory=args.report_directory,
        )
        print(json.dumps({"paths": paths, "quality": build.quality}, ensure_ascii=False, indent=2))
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
        from powercast.data.postgres import load_hourly_to_postgres

        hourly = pd.read_parquet(args.hourly_path)
        with psycopg.connect(database_url) as connection:
            row_count = load_hourly_to_postgres(connection, hourly)
        print(json.dumps({"table": "load_hourly", "row_count": row_count}, indent=2))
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
