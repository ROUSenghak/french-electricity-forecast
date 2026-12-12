"""Read-only, bounded views of frozen evidence and issued live forecasts."""

import json
import sqlite3
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from powercast.data.manifest import sha256_file
from powercast.v2.amendment import final_directory
from powercast.v2.metrics import grouped_scores, interval_scores, point_scores
from powercast.v2.protocol import origin, protocol, stamp
from powercast.v2.runtime import records

Role = Literal["chosen", "reference"]
Vintage = Literal["latest", "first"]
Dimension = Literal["horizon_hours", "region_code", "season", "week", "year"]


def model_name(specification):
    family = specification.get("family", "unknown")
    return {
        "lightgbm": "LightGBM",
        "regional_ridge": "Regional Ridge",
        "pooled_ridge": "Pooled Ridge",
    }.get(family, family.replace("_", " ").title())


@lru_cache(maxsize=32)
def verified_file(path, size, mtime_ns, ctime_ns, expected):
    if sha256_file(Path(path)) != expected:
        raise ValueError("Saved evidence checksum mismatch")
    return path


def final_source(evidence, role):
    if role not in {"chosen", "reference"}:
        raise HTTPException(422, "Unknown final model role")
    base = final_directory(evidence)
    try:
        decision = json.loads((base / "decision.json").read_text())
        path = base / role / "predictions.parquet"
        stat = path.stat()
        key = "predictions_sha256" if role == "chosen" else "reference_predictions_sha256"
        verified_file(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, decision[key])
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, f"Verified final evidence unavailable: {exc}") from exc
    return path, decision


def metadata(path, decision, role):
    return {
        "mode": "frozen_final_evaluation",
        "evaluation_id": decision.get("evaluation_id", decision["freeze_sha256"]),
        "freeze_sha256": decision["freeze_sha256"],
        "role": role,
        "model": decision["selected"] if role == "chosen" else "regional_ridge",
        "source_artifact": f"{path.parent.name}/{path.name}",
        "target_year": 2024,
        "load_availability_hours": 2,
    }


@lru_cache(maxsize=4)
def origin_catalogue(path, digest):
    data = pd.read_parquet(path, columns=["origin_ts_utc", "region_code", "horizon_hours"])
    if data.duplicated(["origin_ts_utc", "region_code", "horizon_hours"]).any():
        raise ValueError("Duplicate saved forecast keys")
    groups = data.groupby("origin_ts_utc", observed=True)
    summary = groups.agg(rows=("region_code", "size"), regions=("region_code", "nunique"))
    summary["complete_grid"] = summary.rows.eq(288) & summary.regions.eq(12)
    return records(summary.reset_index())


def valid_origin(value):
    try:
        return origin(value)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@contextmanager
def readonly(root):
    path = root / "live.sqlite3"
    if not path.exists():
        raise HTTPException(503, "Live database unavailable; start the configured worker")
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("BEGIN")
        yield connection
    finally:
        connection.close()


def live_rows(db, start, end, now, vintage, release_id=None):
    runs = db.execute(
        "SELECT * FROM forecasts WHERE origin>=? AND origin<=? "
        "AND (? IS NULL OR release_id=?) ORDER BY origin,region",
        (start.isoformat(), end.isoformat(), release_id, release_id),
    ).fetchall()
    direction = "ASC" if vintage == "first" else "DESC"
    actuals = db.execute(
        f"""SELECT * FROM (
        SELECT e.forecast_id,e.target,e.actual,e.quality,o.retrieved,o.source_status,
        ROW_NUMBER() OVER (PARTITION BY e.forecast_id,e.target
                          ORDER BY o.retrieved {direction},o.source_id) AS rank
        FROM evaluations e JOIN forecasts f ON f.id=e.forecast_id
        JOIN observations o ON o.region=f.region AND o.target=e.target AND o.source_id=e.source_id
        WHERE f.origin>=? AND f.origin<=? AND e.recorded<=? AND o.retrieved<=?
        ) WHERE rank=1""",
        (start.isoformat(), end.isoformat(), now.isoformat(), now.isoformat()),
    ).fetchall()
    lookup = {(r["forecast_id"], pd.Timestamp(r["target"]).isoformat()): dict(r) for r in actuals}
    points = []
    for run in runs:
        for raw in json.loads(run["payload"])["predictions"]:
            target = pd.Timestamp(raw["target_ts_utc"])
            mature = target + pd.Timedelta(hours=2) <= now
            actual = lookup.get((run["id"], target.isoformat()), {}) if mature else {}
            points.append(
                {
                    **raw,
                    "run_id": run["id"],
                    "release_id": run["release_id"],
                    "origin_ts_utc": run["origin"],
                    "region_code": run["region"],
                    "horizon_hours": int(
                        (target - pd.Timestamp(run["origin"])) / pd.Timedelta(hours=1)
                    ),
                    "target_load_mw": actual.get("actual"),
                    "actual_retrieved": actual.get("retrieved"),
                    "source_status": actual.get("source_status"),
                    "source_kind": actual.get("quality"),
                    "mature": mature,
                    "input_eligible": True,
                    "eligible": bool(actual),
                }
            )
    return pd.DataFrame(points)


def metrics_view(frame):
    if frame.empty:
        return {
            "point": None,
            "interval": None,
            "mean_regional_wape_percent": None,
            "mature_instances": 0,
            "scored_instances": 0,
            "breakdowns": {},
        }
    for column in ["lower_mw", "upper_mw"]:
        if column not in frame:
            frame[column] = np.nan
    frame["target_load_mw"] = pd.to_numeric(frame.target_load_mw, errors="coerce")
    t = pd.to_datetime(frame.target_ts_utc, utc=True)
    frame["year"] = t.dt.year
    frame["week"] = t.dt.strftime("%G-W%V")
    frame["season"] = t.dt.month.map(
        {
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Spring",
            4: "Spring",
            5: "Spring",
            6: "Summer",
            7: "Summer",
            8: "Summer",
            9: "Autumn",
            10: "Autumn",
            11: "Autumn",
        }
    )
    region = grouped_scores(frame, ["region_code"])
    wape = region.wape_percent
    return {
        "point": point_scores(frame),
        "interval": interval_scores(frame),
        "mean_regional_wape_percent": float(wape.mean()) if wape.notna().all() else None,
        "regions_scored": int(wape.notna().sum()),
        "mature_instances": int(frame.mature.sum()),
        "scored_instances": int(frame.eligible.sum()),
        "interval_availability": float(
            frame.loc[frame.eligible, ["lower_mw", "upper_mw"]].notna().all(axis=1).mean()
        )
        if frame.eligible.any()
        else None,
        "breakdowns": {
            key: records(grouped_scores(frame, [key]))
            for key in ["region_code", "horizon_hours", "season", "week", "year"]
        },
    }


def exploration_router(root, evidence):
    router = APIRouter(tags=["Forecast exploration"])

    @router.get("/evidence/final/catalog")
    def final_catalog():
        path, decision = final_source(evidence, "chosen")
        try:
            origins = origin_catalogue(str(path), decision["predictions_sha256"])
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
        return {
            **metadata(path, decision, "chosen"),
            "decision": decision,
            "origins": origins,
            "roles": ["chosen", "reference"],
        }

    @router.get("/evidence/final/curve")
    def final_curve(origin_ts_utc: str, role: Role = "chosen"):
        path, decision = final_source(evidence, role)
        issue = valid_origin(origin_ts_utc)
        frame = pd.read_parquet(path, filters=[("origin_ts_utc", "==", issue)])
        if frame.empty:
            raise HTTPException(404, "No saved final predictions at this origin")
        if frame.duplicated(
            ["region_code", "origin_ts_utc", "target_ts_utc", "horizon_hours"]
        ).any():
            raise HTTPException(503, "Duplicate saved forecast keys")
        return {
            **metadata(path, decision, role),
            "origin_ts_utc": issue.isoformat(),
            "complete_grid": len(frame) == 288,
            "rows": records(frame),
        }

    @router.get("/evidence/final/diagnostics")
    def final_diagnostics(role: Role = "chosen", dimension: Dimension = "horizon_hours"):
        path, decision = final_source(evidence, role)
        source = path.parent / f"by_{dimension}.csv"
        rows = records(pd.read_csv(source, dtype={"region_code": str})) if source.exists() else []
        summary = path.parent / "summary.json"
        return {
            **metadata(path, decision, role),
            "rows": rows,
            "summary": json.loads(summary.read_text()) if summary.exists() else None,
        }

    @router.get("/evidence/final/distribution")
    def final_distribution(
        role: Role = "chosen",
        kind: Literal[
            "residual_quantiles",
            "residual_autocorrelation",
            "intervals_by_region_code",
            "intervals_by_horizon_hours",
        ] = "residual_quantiles",
    ):
        path, decision = final_source(evidence, role)
        source = path.parent / f"{kind}.csv"
        return {
            **metadata(path, decision, role),
            "rows": records(pd.read_csv(source, dtype={"region_code": str}))
            if source.exists()
            else [],
        }

    @router.get("/live/history/origins")
    def history_origins(limit: int = Query(168, ge=1, le=744), before: str | None = None):
        now = pd.Timestamp(stamp())
        stop = valid_origin(before) if before else now.floor("h") + pd.Timedelta(hours=1)
        with readonly(root) as db:
            rows = db.execute(
                "SELECT origin,count(*) AS regions FROM forecasts WHERE origin<? "
                "GROUP BY origin ORDER BY origin DESC LIMIT ?",
                (stop.isoformat(), limit),
            ).fetchall()
            heartbeat = db.execute("SELECT value FROM state WHERE key='heartbeat'").fetchone()
        heartbeat = heartbeat[0] if heartbeat else None
        return {
            "checked_at": now.isoformat(),
            "scheduled_origin": now.floor("h").isoformat(),
            "worker_heartbeat": heartbeat,
            # Same 90-second rule as LiveStore.health.
            "worker_alive": bool(
                heartbeat and (now - pd.Timestamp(heartbeat)).total_seconds() <= 90
            ),
            "origins": [dict(r) for r in rows],
            "next_before": rows[-1]["origin"] if rows else None,
        }

    @router.get("/live/history/curve")
    def history_curve(origin_ts_utc: str, vintage: Vintage = "latest"):
        issue, now = valid_origin(origin_ts_utc), pd.Timestamp(stamp())
        with readonly(root) as db:
            runs = db.execute(
                "SELECT payload FROM forecasts WHERE origin=? ORDER BY region", (issue.isoformat(),)
            ).fetchall()
            frame = live_rows(db, issue, issue, now, vintage)
        found = set(frame.region_code) if len(frame) else set()
        return {
            "origin_ts_utc": issue.isoformat(),
            "scheduled_origin": now.floor("h").isoformat(),
            "checked_at": now.isoformat(),
            "vintage": vintage,
            "missing_regions": sorted(set(protocol()["regions"]) - found),
            "runs": [json.loads(r[0]) for r in runs],
            "rows": records(frame),
        }

    @router.get("/live/performance")
    def performance(
        start: str, end: str, vintage: Vintage = "latest", release_id: str | None = None
    ):
        begin, finish = valid_origin(start), valid_origin(end)
        if finish < begin or finish - begin > pd.Timedelta(days=31):
            raise HTTPException(422, "Choose an ordered origin period of at most 31 days")
        now = pd.Timestamp(stamp())
        with readonly(root) as db:
            frame = live_rows(db, begin, finish, now, vintage, release_id)
        return {
            "mode": "prospective_live",
            "checked_at": now.isoformat(),
            "origin_start": begin.isoformat(),
            "origin_end": finish.isoformat(),
            "vintage": vintage,
            "release_ids": sorted(frame.release_id.unique()) if len(frame) else [],
            "coverage_scope": (
                "Saved forecast instances; scheduled-job availability is reported separately"
            ),
            **metrics_view(frame),
        }

    return router
