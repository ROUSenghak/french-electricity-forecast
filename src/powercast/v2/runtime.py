"""Local runtime locations, append-only observations and immutable issued forecasts."""

import hashlib
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

from powercast.v2.protocol import stamp


def runtime_path():
    default = Path.home() / (
        "Library/Application Support/Powercast/runtime"
        if sys.platform == "darwin"
        else ".local/share/powercast/runtime"
    )
    return Path(os.environ.get("POWERCAST_LIVE_RUNTIME", default)).expanduser()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


class LiveStore:
    def __init__(self, path=None):
        self.path = Path(path or runtime_path() / "live.sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS forecasts (
                    id TEXT PRIMARY KEY, origin TEXT NOT NULL, region TEXT NOT NULL,
                    release_id TEXT NOT NULL, payload TEXT NOT NULL,
                    UNIQUE(origin, region));
                CREATE TABLE IF NOT EXISTS observations (
                    region TEXT NOT NULL, target TEXT NOT NULL, retrieved TEXT NOT NULL,
                    value REAL, quality TEXT NOT NULL, cadence INTEGER NOT NULL,
                    source_id TEXT NOT NULL, source_kind TEXT NOT NULL,
                    PRIMARY KEY(region,target,source_id));
                CREATE INDEX IF NOT EXISTS observation_asof
                    ON observations(region,target,retrieved);
                CREATE TABLE IF NOT EXISTS jobs (
                    id INTEGER PRIMARY KEY, recorded TEXT NOT NULL, origin TEXT NOT NULL,
                    region TEXT NOT NULL, status TEXT NOT NULL, detail TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS evaluations (
                    forecast_id TEXT NOT NULL, target TEXT NOT NULL, source_id TEXT NOT NULL,
                    recorded TEXT NOT NULL, actual REAL NOT NULL, error REAL NOT NULL,
                    quality TEXT NOT NULL, PRIMARY KEY(forecast_id,target,source_id));
                CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS forecasts_no_update BEFORE UPDATE ON forecasts
                    BEGIN SELECT RAISE(ABORT,'Issued forecasts are immutable'); END;
                CREATE TRIGGER IF NOT EXISTS observations_no_update BEFORE UPDATE ON observations
                    BEGIN SELECT RAISE(ABORT,'Observation vintages are immutable'); END;
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(observations)")}
            if "source_status" not in columns:
                db.execute(
                    "ALTER TABLE observations ADD COLUMN source_status TEXT NOT NULL "
                    "DEFAULT 'unknown'"
                )

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def state(self, key, value=None):
        with self.connect() as db:
            if value is not None:
                db.execute(
                    "INSERT INTO state VALUES (?,?) ON CONFLICT(key) "
                    "DO UPDATE SET value=excluded.value",
                    (key, value),
                )
            row = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def attempt(self, origin, region, status, detail):
        with self.connect() as db:
            db.execute(
                "INSERT INTO jobs(recorded,origin,region,status,detail) VALUES (?,?,?,?,?)",
                (stamp(), str(origin), region, status, str(detail)),
            )

    def ingest(self, hourly, *, retrieved_at, source_id, source_kind):
        values = [
            (
                str(r.region_code),
                r.target_ts_utc.isoformat(),
                pd.Timestamp(retrieved_at).isoformat(),
                float(r.target_load_mw) if pd.notna(r.target_load_mw) else None,
                str(r.target_quality_status),
                int(r.source_cadence_minutes),
                source_id,
                source_kind,
                str(getattr(r, "source_status", "unknown")),
            )
            for r in hourly.itertuples(index=False)
        ]
        with self.connect() as db:
            db.executemany(
                "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING", values
            )

    def observations(self, start, end, *, asof, first=False):
        # A later incomplete snapshot does not erase a previously observed complete hour.
        order = "ASC" if first else "DESC"
        with self.connect() as db:
            rows = db.execute(
                f"""SELECT * FROM (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY region,target ORDER BY retrieved {order},source_id) AS rank
                FROM observations WHERE target>=? AND target<=? AND retrieved<?
                    AND value IS NOT NULL AND quality='complete'
                ) WHERE rank=1 ORDER BY region,target""",
                (
                    pd.Timestamp(start).isoformat(),
                    pd.Timestamp(end).isoformat(),
                    pd.Timestamp(asof).isoformat(),
                ),
            ).fetchall()
        frame = pd.DataFrame(
            [dict(r) for r in rows],
            columns=[
                "region",
                "target",
                "retrieved",
                "value",
                "quality",
                "cadence",
                "source_id",
                "source_kind",
                "source_status",
                "rank",
            ],
        )
        return frame.rename(
            columns={"region": "region_code", "target": "target_ts_utc", "value": "target_load_mw"}
        ).assign(target_ts_utc=lambda f: pd.to_datetime(f.target_ts_utc, utc=True))

    def get(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM forecasts WHERE id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, payload):
        with self.connect() as db:
            db.execute(
                "INSERT INTO forecasts VALUES (?,?,?,?,?) ON CONFLICT(origin,region) DO NOTHING",
                (
                    payload["run_id"],
                    payload["origin_ts_utc"],
                    payload["region_code"],
                    payload["release_id"],
                    json.dumps(payload, allow_nan=False),
                ),
            )
            saved = json.loads(
                db.execute(
                    "SELECT payload FROM forecasts WHERE origin=? AND region=?",
                    (payload["origin_ts_utc"], payload["region_code"]),
                ).fetchone()[0]
            )
            db.execute(
                "INSERT INTO jobs(recorded,origin,region,status,detail) VALUES (?,?,?,?,?)",
                (
                    stamp(),
                    payload["origin_ts_utc"],
                    payload["region_code"],
                    "success",
                    saved["run_id"],
                ),
            )
        return saved

    def latest(self, region=None, limit=12):
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM forecasts WHERE (? IS NULL OR region=?) "
                "ORDER BY origin DESC,region LIMIT ?",
                (region, region, limit),
            ).fetchall()
        return [json.loads(r[0]) for r in rows]

    def evaluate(self, now=None):
        now = pd.Timestamp(now or stamp())
        with self.connect() as db:
            # Keep every observation revision as a separate score; never update a run.
            runs = db.execute("SELECT id,origin,payload FROM forecasts").fetchall()
            for run in runs:
                for point in json.loads(run["payload"])["predictions"]:
                    target = pd.Timestamp(point["target_ts_utc"])
                    if target + pd.Timedelta(hours=2) > now:
                        continue
                    observations = db.execute(
                        "SELECT * FROM observations WHERE region=? AND target=? AND retrieved<? "
                        "AND value IS NOT NULL AND quality='complete'",
                        (point["region_code"], target.isoformat(), now.isoformat()),
                    ).fetchall()
                    for actual in observations:
                        db.execute(
                            "INSERT INTO evaluations VALUES (?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                            (
                                run["id"],
                                target.isoformat(),
                                actual["source_id"],
                                now.isoformat(),
                                actual["value"],
                                point["prediction_mw"] - actual["value"],
                                actual["source_kind"],
                            ),
                        )

    def evaluations(self, run_id):
        with self.connect() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT e.*,o.retrieved AS actual_retrieved,o.cadence FROM evaluations e "
                    "JOIN forecasts f ON f.id=e.forecast_id "
                    "JOIN observations o ON o.region=f.region AND o.target=e.target "
                    "AND o.source_id=e.source_id WHERE forecast_id=? "
                    "ORDER BY e.target,o.retrieved",
                    (run_id,),
                )
            ]

    def health(self, now=None):
        now = pd.Timestamp(now or stamp())
        with self.connect() as db:
            rows = [
                dict(r)
                for r in db.execute(
                    "SELECT region,MAX(target) AS latest_hour,MAX(retrieved) AS retrieved "
                    "FROM observations WHERE value IS NOT NULL AND quality='complete' "
                    "AND retrieved<? GROUP BY region",
                    (now.isoformat(),),
                )
            ]
            jobs = [dict(r) for r in db.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT 288")]
            count = db.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
            start = db.execute("SELECT MIN(origin) FROM jobs WHERE region!='source'").fetchone()[0]
            successful = db.execute(
                "SELECT COUNT(*) FROM forecasts WHERE origin>=?",
                ((now - pd.Timedelta(days=7)).isoformat(),),
            ).fetchone()[0]
        pilot_start = self.state("pilot_started")
        elapsed = (
            max(0, (now - pd.Timestamp(pilot_start)).total_seconds() / 86400) if pilot_start else 0
        )
        for row in rows:
            age = (now.floor("h") - pd.Timestamp(row["latest_hour"])).total_seconds() / 3600
            row["load_age_hours"] = age
            row["status"] = "fresh" if age <= 2 else "stale"
        heartbeat = self.state("heartbeat")
        from powercast.v2.pilot import pilot_evidence

        pilot = pilot_evidence(self.path.parent, now, database=self.path)
        return {
            "mode": "live_shadow",
            "checked_at": now.isoformat(),
            "saved_forecasts": count,
            "freshness": rows,
            "recent_jobs": jobs,
            "worker_heartbeat": self.state("heartbeat"),
            "worker_alive": bool(
                heartbeat and (now - pd.Timestamp(heartbeat)).total_seconds() <= 90
            ),
            "operational_collection_started": start,
            "seven_day_evidence": {
                "elapsed_days": elapsed,
                "pilot_started": pilot_start,
                "required_days": 7,
                "expected_region_origins": 2016,
                "successful_last_seven_days": successful,
                "availability": pilot.get("availability_due_so_far"),
                "observation_period_complete": pilot["seven_day_collection_complete"],
                "seasonal_reliability_established": False,
                "prospective_audit": pilot,
            },
        }

    def backup(self, destination):
        destination = Path(destination)
        if destination.exists():
            raise ValueError("Backup destination already exists")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as source, sqlite3.connect(destination) as target:
            source.backup(target)
            if target.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Backup integrity failed")
        return destination

    @staticmethod
    def restore(source, destination):
        destination = Path(destination)
        if destination.exists():
            raise ValueError("Restore requires a new destination; stop services before switching")
        with sqlite3.connect(f"file:{Path(source).resolve()}?mode=ro", uri=True) as original:
            if original.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Source backup failed integrity check")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(destination) as target:
                original.backup(target)
        return LiveStore(destination)
