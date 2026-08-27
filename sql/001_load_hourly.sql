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
);

-- Migration path for a table created by the earlier schema. The canonical loader backfills
-- every row before making this column NOT NULL and installing the named consistency check.
ALTER TABLE load_hourly
ADD COLUMN IF NOT EXISTS target_quality_status TEXT;
