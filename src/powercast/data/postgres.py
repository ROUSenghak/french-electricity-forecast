"""PostgreSQL persistence for validated canonical RTE targets."""

from collections.abc import Sequence
from typing import Any, Protocol

import pandas as pd

LOAD_HOURLY_DDL = """
CREATE TABLE IF NOT EXISTS load_hourly (
    ts_utc TIMESTAMPTZ PRIMARY KEY,
    load_mw DOUBLE PRECISION,
    observation_count SMALLINT NOT NULL CHECK (observation_count BETWEEN 0 AND 2),
    target_quality_status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (
        (observation_count = 2 AND load_mw IS NOT NULL)
        OR (observation_count <> 2 AND load_mw IS NULL)
    ),
    CONSTRAINT load_hourly_target_quality_status_check CHECK (
        (observation_count = 0 AND target_quality_status = 'missing')
        OR (observation_count = 1 AND target_quality_status = 'incomplete')
        OR (
            observation_count = 2
            AND target_quality_status IN ('definitive', 'consolidated', 'mixed')
        )
    )
)
""".strip()

LOAD_HOURLY_ADD_QUALITY_COLUMN = """
ALTER TABLE load_hourly
ADD COLUMN IF NOT EXISTS target_quality_status TEXT
""".strip()

LOAD_HOURLY_FINALIZE_SCHEMA = (
    """
    ALTER TABLE load_hourly
    ALTER COLUMN target_quality_status SET NOT NULL
    """.strip(),
    """
    DO $$
    BEGIN
        IF NOT EXISTS (
            SELECT 1 FROM pg_constraint
            WHERE conrelid = 'load_hourly'::regclass
              AND conname = 'load_hourly_target_quality_status_check'
        ) THEN
            ALTER TABLE load_hourly
            ADD CONSTRAINT load_hourly_target_quality_status_check CHECK (
                (observation_count = 0 AND target_quality_status = 'missing')
                OR (observation_count = 1 AND target_quality_status = 'incomplete')
                OR (
                    observation_count = 2
                    AND target_quality_status IN ('definitive', 'consolidated', 'mixed')
                )
            );
        END IF;
    END
    $$
    """.strip(),
)

LOAD_HOURLY_UPSERT = """
INSERT INTO load_hourly (ts_utc, load_mw, observation_count, target_quality_status)
VALUES (%s, %s, %s, %s)
ON CONFLICT (ts_utc) DO UPDATE SET
    load_mw = EXCLUDED.load_mw,
    observation_count = EXCLUDED.observation_count,
    target_quality_status = EXCLUDED.target_quality_status
WHERE NOT (
    load_hourly.observation_count = 2
    AND EXCLUDED.observation_count <> 2
)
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


def _postgres_rows(hourly: pd.DataFrame) -> list[tuple[Any, float | None, int, str]]:
    required = {"ts_utc", "load_mw", "observation_count", "target_quality_status"}
    missing = sorted(required - set(hourly.columns))
    if missing:
        raise ValueError(f"Hourly frame is missing columns: {missing}")
    timestamps = pd.to_datetime(hourly["ts_utc"], utc=True, errors="coerce")
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise ValueError("Hourly timestamps must be valid and unique")
    counts = pd.to_numeric(hourly["observation_count"], errors="coerce")
    if counts.isna().any() or not counts.isin([0, 1, 2]).all():
        raise ValueError("observation_count must be an integer from 0 to 2")
    loads = pd.to_numeric(hourly["load_mw"], errors="coerce")
    invalid_complete = counts.eq(2) & loads.isna()
    invalid_incomplete = counts.ne(2) & loads.notna()
    if invalid_complete.any() or invalid_incomplete.any():
        raise ValueError("Only complete two-observation hours may have a load value")
    quality = hourly["target_quality_status"].astype("string")
    if quality.isna().any():
        raise ValueError("target_quality_status must not be null")
    valid_quality = (
        (counts.eq(0) & quality.eq("missing"))
        | (counts.eq(1) & quality.eq("incomplete"))
        | (counts.eq(2) & quality.isin(["definitive", "consolidated", "mixed"]))
    )
    if not valid_quality.all():
        raise ValueError("target_quality_status is inconsistent with observation_count")
    return [
        (
            timestamp.to_pydatetime(),
            None if pd.isna(load) else float(load),
            int(count),
            str(status),
        )
        for timestamp, load, count, status in zip(timestamps, loads, counts, quality, strict=True)
    ]


def load_hourly_to_postgres(connection: Connection, hourly: pd.DataFrame) -> int:
    """Idempotently populate ``load_hourly`` and return its final row count."""

    rows = _postgres_rows(hourly)
    try:
        with connection.cursor() as cursor:
            cursor.execute(LOAD_HOURLY_DDL)
            cursor.execute(LOAD_HOURLY_ADD_QUALITY_COLUMN)
            cursor.executemany(LOAD_HOURLY_UPSERT, rows)
            for statement in LOAD_HOURLY_FINALIZE_SCHEMA:
                cursor.execute(statement)
            cursor.execute("SELECT COUNT(*) FROM load_hourly")
            count = int(cursor.fetchone()[0])
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return count
