from datetime import date
from typing import Any

import pandas as pd

from powercast.data.calendar_postgres import (
    CALENDAR_DDL,
    CALENDAR_UPSERT,
    load_calendar_to_postgres,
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


def test_calendar_schema_and_loader_preserve_civil_dates_and_null_names() -> None:
    frame = pd.DataFrame(
        {
            "date_local": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")],
            "is_public_holiday": [True, False],
            "public_holiday_name": ["1er janvier", pd.NA],
            "is_school_holiday_zone_a": [True, False],
            "is_school_holiday_zone_b": [True, False],
            "is_school_holiday_zone_c": [True, False],
        }
    )
    connection = FakeConnection()

    count = load_calendar_to_postgres(connection, frame)

    assert "date_local DATE PRIMARY KEY" in CALENDAR_DDL
    assert "ON CONFLICT (date_local) DO UPDATE" in CALENDAR_UPSERT
    assert count == 2
    assert connection.active_cursor.rows[0][0] == date(2024, 1, 1)
    assert connection.active_cursor.rows[1][2] is None
    assert connection.committed is True
