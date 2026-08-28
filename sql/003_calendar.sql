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
);
