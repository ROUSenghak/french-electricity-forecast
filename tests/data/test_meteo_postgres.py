from typing import Any

import pandas as pd

from powercast.data.meteo_postgres import WEATHER_DDL, load_weather_to_postgres


class FakeCursor:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.batches: list[list[tuple[Any, ...]]] = []

    def execute(self, query: str, params: Any = None) -> None:
        self.queries.append(query)

    def executemany(self, query: str, params_seq: Any) -> None:
        self.queries.append(query)
        self.batches.append(list(params_seq))

    def fetchone(self) -> tuple[int, int, int]:
        return tuple(len(batch) for batch in self.batches)  # type: ignore[return-value]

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


def test_weather_schema_and_idempotent_rows_preserve_nulls() -> None:
    stations = pd.DataFrame(
        {
            "station_id": ["75114001"],
            "station_name": ["PARIS-MONTSOURIS"],
            "latitude": [48.821667],
            "longitude": [2.337833],
            "altitude_m": [75],
            "department": ["75"],
            "geographic_role": ["north-central urban"],
        }
    )
    hourly = pd.DataFrame(
        {
            "station_id": ["75114001", "75114001"],
            "ts_utc": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T01:00Z"], utc=True),
            "temperature_c": [10.0, float("nan")],
            "temperature_quality_code": [1, pd.NA],
            "source_file": ["source.csv.gz", pd.NA],
        }
    )
    national = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T01:00Z"], utc=True),
            "temperature_c": [10.0, float("nan")],
            "station_count": [1, 0],
            "reported_station_count": [1, 0],
            "doubtful_station_count": [0, 0],
        }
    )
    connection = FakeConnection()

    counts = load_weather_to_postgres(
        connection, stations=stations, hourly=hourly, national=national
    )

    assert "TIMESTAMPTZ" in WEATHER_DDL
    assert "PRIMARY KEY (station_id, ts_utc)" in WEATHER_DDL
    assert counts == {"weather_station": 1, "weather_hourly": 2, "weather_fr_hourly": 2}
    assert connection.active_cursor.batches[1][1][2:] == (None, None, None)
    assert connection.committed is True
