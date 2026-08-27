from typing import Any

import pandas as pd
import pytest

from powercast.data.postgres import (
    LOAD_HOURLY_ADD_QUALITY_COLUMN,
    LOAD_HOURLY_DDL,
    LOAD_HOURLY_UPSERT,
    load_hourly_to_postgres,
)


class FakeCursor:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.rows: list[tuple[Any, ...]] = []

    def execute(self, query: str, params: Any = None) -> None:
        self.queries.append(query)

    def executemany(self, query: str, params_seq: Any) -> None:
        self.queries.append(query)
        self.rows = list(params_seq)

    def fetchone(self) -> tuple[int]:
        return (len(self.rows),)

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        return None


class FakeConnection:
    def __init__(self) -> None:
        self.active_cursor = FakeCursor()
        self.committed = False
        self.rolled_back = False

    def cursor(self) -> FakeCursor:
        return self.active_cursor

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


def test_postgres_load_hourly_schema_and_rows() -> None:
    hourly = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T08:00:00Z", "2024-01-01T09:00:00Z"], utc=True),
            "load_mw": [59000.0, float("nan")],
            "observation_count": [2, 0],
            "target_quality_status": ["definitive", "missing"],
        }
    )
    connection = FakeConnection()

    row_count = load_hourly_to_postgres(connection, hourly)

    assert "TIMESTAMPTZ PRIMARY KEY" in LOAD_HOURLY_DDL
    assert "target_quality_status TEXT NOT NULL" in LOAD_HOURLY_DDL
    assert "ADD COLUMN IF NOT EXISTS target_quality_status" in LOAD_HOURLY_ADD_QUALITY_COLUMN
    assert "ON CONFLICT (ts_utc)" in LOAD_HOURLY_UPSERT
    assert "EXCLUDED.observation_count <> 2" in LOAD_HOURLY_UPSERT
    assert row_count == 2
    assert connection.committed is True
    assert connection.rolled_back is False
    assert connection.active_cursor.rows[0][1:] == (59000.0, 2, "definitive")
    assert connection.active_cursor.rows[1][1:] == (None, 0, "missing")


def test_postgres_loader_is_idempotent_for_same_fixture() -> None:
    hourly = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-12-31T23:00:00Z"], utc=True),
            "load_mw": [64637.0],
            "observation_count": [2],
            "target_quality_status": ["consolidated"],
        }
    )
    connection = FakeConnection()

    first_count = load_hourly_to_postgres(connection, hourly)
    first_rows = connection.active_cursor.rows.copy()
    second_count = load_hourly_to_postgres(connection, hourly)

    assert first_count == second_count == 1
    assert connection.active_cursor.rows == first_rows
    assert connection.active_cursor.rows[0][3] == "consolidated"


def test_postgres_loader_rejects_inconsistent_quality_status() -> None:
    hourly = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T08:00:00Z"], utc=True),
            "load_mw": [float("nan")],
            "observation_count": [0],
            "target_quality_status": ["definitive"],
        }
    )

    with pytest.raises(ValueError, match="inconsistent"):
        load_hourly_to_postgres(FakeConnection(), hourly)
