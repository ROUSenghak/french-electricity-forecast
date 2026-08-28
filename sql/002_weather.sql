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
);
