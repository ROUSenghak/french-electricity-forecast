"""Prospective evidence counts scheduled opportunities, including downtime."""

import json
import sqlite3

import pandas as pd

from powercast.v2.protocol import protocol, stamp


def pilot_evidence(root, now=None, *, database=None):
    now = pd.Timestamp(now or stamp())
    path = database or root / "live.sqlite3"
    if not path.exists():
        return {"status": "not_started", "seven_day_collection_complete": False}
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        state = dict(db.execute("SELECT key,value FROM state"))
        if not state.get("pilot_started"):
            return {"status": "not_started", "seven_day_collection_complete": False}
        start = pd.Timestamp(state["pilot_started"])
        end = start + pd.Timedelta(days=7)
        stop = min(end, (now - pd.Timedelta(seconds=60)).floor("h") + pd.Timedelta(hours=1))
        origins = pd.date_range(start, stop, inclusive="left", freq="h") if stop > start else []
        expected = {(o.isoformat(), r) for o in origins for r in protocol()["regions"]}
        saved = db.execute(
            "SELECT id,origin,region,payload FROM forecasts WHERE origin>=? AND origin<?",
            (start.isoformat(), stop.isoformat()),
        ).fetchall()
        jobs = set(
            db.execute(
                "SELECT DISTINCT origin,region FROM jobs WHERE julianday(origin)>=julianday(?) "
                "AND julianday(origin)<julianday(?) AND region!='source'",
                (start.isoformat(), stop.isoformat()),
            ).fetchall()
        )
        success = {(o, r) for _, o, r, _ in saved} & expected
        jobs = {(pd.Timestamp(o).isoformat(), r) for o, r in jobs}
        accounted = (jobs | success) & expected
        scored = set(
            db.execute(
                "SELECT DISTINCT e.forecast_id,e.target FROM evaluations e "
                "JOIN forecasts f ON f.id=e.forecast_id WHERE f.origin>=? "
                "AND f.origin<? AND e.recorded<=?",
                (start.isoformat(), stop.isoformat(), now.isoformat()),
            ).fetchall()
        )
    mature = {
        (ident, pd.Timestamp(p["target_ts_utc"]).isoformat())
        for ident, _, _, raw in saved
        for p in json.loads(raw)["predictions"]
        if pd.Timestamp(p["target_ts_utc"]) + pd.Timedelta(hours=2) <= now
    }
    observed = {(ident, pd.Timestamp(t).isoformat()) for ident, t in scored}
    return {
        "checked_at": now.isoformat(),
        "status": "collecting" if now < end else "collection_window_elapsed",
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "expected_full_week_jobs": 2016,
        "jobs_due_so_far": len(expected),
        "successful_jobs": len(success),
        "accounted_jobs": len(accounted),
        "unaccounted_jobs": len(expected - accounted),
        "availability_due_so_far": len(success) / len(expected) if expected else None,
        "seven_day_collection_complete": now >= end and len(accounted) == 2016,
        "mature_forecast_instances": len(mature),
        "scored_mature_instances": len(mature & observed),
        "actual_coverage_on_mature_forecasts": len(mature & observed) / len(mature)
        if mature
        else None,
        "worker_alive": bool(
            state.get("heartbeat")
            and (now - pd.Timestamp(state["heartbeat"])).total_seconds() <= 90
        ),
        "seasonal_reliability_established": False,
    }
