"""PostgreSQL persistence for validated canonical Météo-France observations."""

from collections.abc import Sequence
from typing import Any, Protocol

import pandas as pd

WEATHER_DDL = """
CREATE TABLE IF NOT EXISTS weather_station (
    station_id TEXT PRIMARY KEY CHECK (station_id ~ '^[0-9]{8}$'),
    station_name TEXT NOT NULL,
    latitude DOUBLE PRECISION NOT NULL CHECK (latitude BETWEEN -90 AND 90),
    longitude DOUBLE PRECISION NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    altitude_m INTEGER NOT NULL,
    department TEXT NOT NULL,
    geographic_role TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS weather_hourly (
    station_id TEXT NOT NULL REFERENCES weather_station (station_id),
    ts_utc TIMESTAMPTZ NOT NULL,
    temperature_c DOUBLE PRECISION CHECK (temperature_c BETWEEN -80 AND 60),
    temperature_quality_code SMALLINT CHECK (temperature_quality_code IN (0, 1, 2, 9)),
    source_file TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (station_id, ts_utc)
);
CREATE TABLE IF NOT EXISTS weather_fr_hourly (
    ts_utc TIMESTAMPTZ PRIMARY KEY,
    temperature_c DOUBLE PRECISION CHECK (temperature_c BETWEEN -80 AND 60),
    station_count SMALLINT NOT NULL CHECK (station_count BETWEEN 0 AND 12),
    reported_station_count SMALLINT NOT NULL CHECK (reported_station_count BETWEEN 0 AND 12),
    doubtful_station_count SMALLINT NOT NULL CHECK (doubtful_station_count BETWEEN 0 AND 12),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (station_count = reported_station_count - doubtful_station_count),
    CHECK (
        (station_count = 0 AND temperature_c IS NULL)
        OR (station_count > 0 AND temperature_c IS NOT NULL)
    )
)
""".strip()

STATION_UPSERT = """
INSERT INTO weather_station (
    station_id, station_name, latitude, longitude, altitude_m, department, geographic_role
)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (station_id) DO UPDATE SET
    station_name = EXCLUDED.station_name,
    latitude = EXCLUDED.latitude,
    longitude = EXCLUDED.longitude,
    altitude_m = EXCLUDED.altitude_m,
    department = EXCLUDED.department,
    geographic_role = EXCLUDED.geographic_role
""".strip()

HOURLY_UPSERT = """
INSERT INTO weather_hourly (
    station_id, ts_utc, temperature_c, temperature_quality_code, source_file
)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (station_id, ts_utc) DO UPDATE SET
    temperature_c = EXCLUDED.temperature_c,
    temperature_quality_code = EXCLUDED.temperature_quality_code,
    source_file = EXCLUDED.source_file
""".strip()

NATIONAL_UPSERT = """
INSERT INTO weather_fr_hourly (
    ts_utc, temperature_c, station_count, reported_station_count, doubtful_station_count
)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (ts_utc) DO UPDATE SET
    temperature_c = EXCLUDED.temperature_c,
    station_count = EXCLUDED.station_count,
    reported_station_count = EXCLUDED.reported_station_count,
    doubtful_station_count = EXCLUDED.doubtful_station_count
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


def _optional_float(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)


def _optional_int(value: Any) -> int | None:
    return None if pd.isna(value) else int(value)


def _optional_text(value: Any) -> str | None:
    return None if pd.isna(value) else str(value)


def _station_rows(stations: pd.DataFrame) -> list[tuple[Any, ...]]:
    required = {
        "station_id",
        "station_name",
        "latitude",
        "longitude",
        "altitude_m",
        "department",
        "geographic_role",
    }
    missing = sorted(required - set(stations.columns))
    if missing:
        raise ValueError(f"Station frame is missing columns: {missing}")
    if stations["station_id"].astype(str).duplicated().any():
        raise ValueError("Station identifiers must be unique")
    return [
        (
            str(row.station_id),
            str(row.station_name),
            float(row.latitude),
            float(row.longitude),
            int(row.altitude_m),
            str(row.department),
            str(row.geographic_role),
        )
        for row in stations.itertuples(index=False)
    ]


def _hourly_rows(hourly: pd.DataFrame, station_ids: set[str]) -> list[tuple[Any, ...]]:
    required = {
        "station_id",
        "ts_utc",
        "temperature_c",
        "temperature_quality_code",
        "source_file",
    }
    missing = sorted(required - set(hourly.columns))
    if missing:
        raise ValueError(f"Weather-hourly frame is missing columns: {missing}")
    timestamps = pd.to_datetime(hourly["ts_utc"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Weather-hourly timestamps must be valid")
    keys = pd.DataFrame({"station_id": hourly["station_id"].astype(str), "ts_utc": timestamps})
    if keys.duplicated().any():
        raise ValueError("Weather station/hour keys must be unique")
    unknown_stations = sorted(set(keys["station_id"]) - station_ids)
    if unknown_stations:
        raise ValueError(f"Weather-hourly frame contains unknown stations: {unknown_stations}")
    temperatures = pd.to_numeric(hourly["temperature_c"], errors="coerce")
    invalid_temperature = temperatures.notna() & ~temperatures.between(-80, 60)
    if invalid_temperature.any():
        raise ValueError("Weather-hourly temperatures are outside the accepted range")
    quality = pd.to_numeric(hourly["temperature_quality_code"], errors="coerce")
    if (quality.notna() & ~quality.isin([0, 1, 2, 9])).any():
        raise ValueError("Weather-hourly quality codes are invalid")
    return [
        (
            station_id,
            timestamp.to_pydatetime(),
            _optional_float(temperature),
            _optional_int(code),
            _optional_text(source_file),
        )
        for station_id, timestamp, temperature, code, source_file in zip(
            keys["station_id"],
            timestamps,
            temperatures,
            quality,
            hourly["source_file"],
            strict=True,
        )
    ]


def _national_rows(national: pd.DataFrame) -> list[tuple[Any, ...]]:
    required = {
        "ts_utc",
        "temperature_c",
        "station_count",
        "reported_station_count",
        "doubtful_station_count",
    }
    missing = sorted(required - set(national.columns))
    if missing:
        raise ValueError(f"National-weather frame is missing columns: {missing}")
    timestamps = pd.to_datetime(national["ts_utc"], utc=True, errors="coerce")
    if timestamps.isna().any() or timestamps.duplicated().any():
        raise ValueError("National-weather timestamps must be valid and unique")
    temperatures = pd.to_numeric(national["temperature_c"], errors="coerce")
    counts = pd.to_numeric(national["station_count"], errors="coerce")
    reported = pd.to_numeric(national["reported_station_count"], errors="coerce")
    doubtful = pd.to_numeric(national["doubtful_station_count"], errors="coerce")
    if counts.isna().any() or reported.isna().any() or doubtful.isna().any():
        raise ValueError("National-weather station counts must not be null")
    if not ((counts == reported - doubtful) & counts.between(0, 12)).all():
        raise ValueError("National-weather station counts are inconsistent")
    invalid_load = (counts.eq(0) & temperatures.notna()) | (counts.gt(0) & temperatures.isna())
    if invalid_load.any():
        raise ValueError("National temperature is inconsistent with station_count")
    return [
        (
            timestamp.to_pydatetime(),
            _optional_float(temperature),
            int(count),
            int(reported_count),
            int(doubtful_count),
        )
        for timestamp, temperature, count, reported_count, doubtful_count in zip(
            timestamps, temperatures, counts, reported, doubtful, strict=True
        )
    ]


def load_weather_to_postgres(
    connection: Connection,
    *,
    stations: pd.DataFrame,
    hourly: pd.DataFrame,
    national: pd.DataFrame,
) -> dict[str, int]:
    """Idempotently load canonical weather tables and return final database counts."""

    station_rows = _station_rows(stations)
    station_ids = {row[0] for row in station_rows}
    hourly_rows = _hourly_rows(hourly, station_ids)
    national_rows = _national_rows(national)
    try:
        with connection.cursor() as cursor:
            cursor.execute(WEATHER_DDL)
            cursor.executemany(STATION_UPSERT, station_rows)
            cursor.executemany(HOURLY_UPSERT, hourly_rows)
            cursor.executemany(NATIONAL_UPSERT, national_rows)
            cursor.execute(
                "SELECT "
                "(SELECT COUNT(*) FROM weather_station), "
                "(SELECT COUNT(*) FROM weather_hourly), "
                "(SELECT COUNT(*) FROM weather_fr_hourly)"
            )
            station_count, hourly_count, national_count = cursor.fetchone()
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return {
        "weather_station": int(station_count),
        "weather_hourly": int(hourly_count),
        "weather_fr_hourly": int(national_count),
    }
