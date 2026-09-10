"""Small read-only operational summaries for the human-facing status report."""

import json
import sqlite3

import pandas as pd

from powercast.v2.protocol import stamp


def source_attempt_summary(jobs):
    """Describe logged source failures without inferring unrecorded recoveries."""
    stages = {
        "ingest_failed": (
            "Demand ingestion",
            "ingested",
            "May prevent complete forecast inputs",
            "Next hourly fetch at minute 50; inspect demand freshness",
        ),
        "revision_fetch_failed": (
            "Consolidated revisions",
            None,
            "Delays revised actuals and scores",
            "Next daily attempt after successful demand ingestion; inspect source access",
        ),
        "weather_date_failed": (
            "Weather archive",
            None,
            "Challenger archive only; active model excludes weather",
            "Next daily attempt after successful demand ingestion; inspect weather source",
        ),
        "calendar_date_failed": (
            "Calendar refresh",
            None,
            "May leave required calendar inputs unavailable",
            "Next daily attempt after successful demand ingestion; inspect calendar coverage",
        ),
    }
    rows = []
    for failure, (stage, success, effect, retry) in stages.items():
        failures = [j for j in jobs if j.get("status") == failure]
        if not failures:
            continue
        last = max(failures, key=lambda j: pd.Timestamp(j["recorded"]))
        recoveries = [
            j
            for j in jobs
            if success
            and j.get("status") == success
            and pd.Timestamp(j["recorded"]) > pd.Timestamp(last["recorded"])
        ]
        recovered = (
            min(recoveries, key=lambda j: pd.Timestamp(j["recorded"])) if recoveries else None
        )
        rows.append(
            {
                "Stage": stage,
                "Last logged failure": last["recorded"],
                "Recovery evidence": recovered["recorded"]
                if recovered
                else "Not recorded in this window",
                "Effect": effect,
                "Retry / action": retry,
            }
        )
    return rows


def operational_status(root):
    result = {
        "model": None,
        "latest_origin": None,
        "latest_regions": 0,
        "freshness": [],
        "source_jobs": [],
        "worker_heartbeat": None,
        "worker_alive": False,
    }
    pointer = root / "registry/active.json"
    if pointer.exists():
        active = json.loads(pointer.read_text())
        manifest = root / "registry/releases" / active["release_id"] / "manifest.json"
        if manifest.exists():
            result["model"] = (
                json.loads(manifest.read_text()).get("specification", {}).get("family")
            )
    path = root / "live.sqlite3"
    if not path.exists():
        return result
    now = pd.Timestamp(stamp())
    with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5) as db:
        db.row_factory = sqlite3.Row
        state = dict(db.execute("SELECT key,value FROM state"))
        result["worker_heartbeat"] = state.get("heartbeat")
        result["worker_alive"] = bool(
            state.get("heartbeat")
            and 0 <= (now - pd.Timestamp(state["heartbeat"])).total_seconds() <= 90
        )
        latest = db.execute(
            "SELECT origin,count(*) AS regions FROM forecasts "
            "GROUP BY origin ORDER BY origin DESC LIMIT 1"
        ).fetchone()
        if latest:
            result.update(latest_origin=latest["origin"], latest_regions=latest["regions"])
        fresh = db.execute(
            "SELECT region,MAX(target) AS latest_hour FROM observations "
            "WHERE value IS NOT NULL AND quality='complete' AND retrieved<? GROUP BY region",
            (now.isoformat(),),
        ).fetchall()
        result["freshness"] = [
            {
                **dict(r),
                "age_hours": (now.floor("h") - pd.Timestamp(r["latest_hour"])).total_seconds()
                / 3600,
            }
            for r in fresh
        ]
        result["source_jobs"] = [
            dict(r)
            for r in db.execute(
                "SELECT recorded,status,detail FROM jobs WHERE region='source' "
                "ORDER BY id DESC LIMIT 6"
            )
        ]
    return result
