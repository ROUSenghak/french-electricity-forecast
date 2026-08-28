"""PostgreSQL persistence for the validated French civil calendar."""

from collections.abc import Sequence
from datetime import date
from typing import Any, Protocol

import pandas as pd

CALENDAR_DDL = """
CREATE TABLE IF NOT EXISTS calendar_day (
    date_local DATE PRIMARY KEY,
    is_public_holiday BOOLEAN NOT NULL,
    public_holiday_name TEXT,
    is_school_holiday_zone_a BOOLEAN NOT NULL,
    is_school_holiday_zone_b BOOLEAN NOT NULL,
    is_school_holiday_zone_c BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (
        (is_public_holiday AND public_holiday_name IS NOT NULL)
        OR (NOT is_public_holiday AND public_holiday_name IS NULL)
    )
)
""".strip()

CALENDAR_UPSERT = """
INSERT INTO calendar_day (
    date_local,
    is_public_holiday,
    public_holiday_name,
    is_school_holiday_zone_a,
    is_school_holiday_zone_b,
    is_school_holiday_zone_c
)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (date_local) DO UPDATE SET
    is_public_holiday = EXCLUDED.is_public_holiday,
    public_holiday_name = EXCLUDED.public_holiday_name,
    is_school_holiday_zone_a = EXCLUDED.is_school_holiday_zone_a,
    is_school_holiday_zone_b = EXCLUDED.is_school_holiday_zone_b,
    is_school_holiday_zone_c = EXCLUDED.is_school_holiday_zone_c
""".strip()


class Cursor(Protocol):
    def execute(self, query: str, params: Sequence[Any] | None = None) -> Any: ...

    def executemany(self, query: str, params_seq: Sequence[Sequence[Any]]) -> Any: ...

    def fetchone(self) -> Sequence[Any]: ...

    def __enter__(self) -> "Cursor": ...

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None: ...


class Connection(Protocol):
    def cursor(self) -> Cursor: ...

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


def _as_date(value: Any) -> date:
    if type(value) is date:
        return value
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid calendar date: {value}") from error
    if pd.isna(timestamp) or timestamp.tzinfo is not None or timestamp != timestamp.normalize():
        raise ValueError(f"Calendar date must be a timezone-free civil date: {value}")
    return timestamp.date()


def _calendar_rows(calendar_day: pd.DataFrame) -> list[tuple[Any, ...]]:
    required = {
        "date_local",
        "is_public_holiday",
        "public_holiday_name",
        "is_school_holiday_zone_a",
        "is_school_holiday_zone_b",
        "is_school_holiday_zone_c",
    }
    missing = sorted(required - set(calendar_day.columns))
    if missing:
        raise ValueError(f"Calendar frame is missing columns: {missing}")
    dates = calendar_day["date_local"].map(_as_date)
    if dates.duplicated().any():
        raise ValueError("Calendar local dates must be unique")
    flag_columns = [
        "is_public_holiday",
        "is_school_holiday_zone_a",
        "is_school_holiday_zone_b",
        "is_school_holiday_zone_c",
    ]
    if calendar_day[flag_columns].isna().any().any():
        raise ValueError("Calendar indicator columns must not be null")
    if not all(pd.api.types.is_bool_dtype(calendar_day[column]) for column in flag_columns):
        raise ValueError("Calendar indicator columns must be boolean")
    public_flags = calendar_day["is_public_holiday"].astype(bool)
    names = calendar_day["public_holiday_name"]
    inconsistent = (public_flags & names.isna()) | (~public_flags & names.notna())
    if inconsistent.any():
        raise ValueError("Public-holiday names are inconsistent with their indicator")
    return [
        (
            local_date,
            bool(public_holiday),
            None if pd.isna(name) else str(name),
            bool(zone_a),
            bool(zone_b),
            bool(zone_c),
        )
        for local_date, public_holiday, name, zone_a, zone_b, zone_c in zip(
            dates,
            calendar_day["is_public_holiday"],
            names,
            calendar_day["is_school_holiday_zone_a"],
            calendar_day["is_school_holiday_zone_b"],
            calendar_day["is_school_holiday_zone_c"],
            strict=True,
        )
    ]


def load_calendar_to_postgres(connection: Connection, calendar_day: pd.DataFrame) -> int:
    """Idempotently load canonical calendar rows and return the final table count."""

    rows = _calendar_rows(calendar_day)
    try:
        with connection.cursor() as cursor:
            cursor.execute(CALENDAR_DDL)
            cursor.executemany(CALENDAR_UPSERT, rows)
            cursor.execute("SELECT COUNT(*) FROM calendar_day")
            count = cursor.fetchone()[0]
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return int(count)
