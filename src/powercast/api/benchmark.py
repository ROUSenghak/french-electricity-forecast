"""Read-only views of the retrospective Sep–Dec 2026 benchmark and the release's 2024 test."""

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from powercast.v2.metrics import grouped_scores, interval_scores, point_scores
from powercast.v2.registry import active_release
from powercast.v2.runtime import records

MODELS = ["lightgbm", "chronos2", "weekly_naive"]
REGION = "^(11|24|27|28|32|44|52|53|75|76|84|93)$"


@lru_cache(maxsize=2)
def cohort(path, mtime_ns):
    # The scored cohort: rows whose inputs the release requires were complete (as in the script).
    frame = pd.read_parquet(path)
    return frame.loc[frame.input_eligible].reset_index(drop=True)


@lru_cache(maxsize=2)
def monthly_wape(path, mtime_ns):
    rows = cohort(path, mtime_ns)
    rows = rows.assign(month=rows.target_ts_utc.dt.strftime("%Y-%m"))
    return {
        m: grouped_scores(rows, ["month"], m).set_index("month").wape_percent.to_dict()
        for m in MODELS
    }


def benchmark_router(sources, record, runtime):
    """sources: full predictions first, then the committed sample; record: committed summary."""
    router = APIRouter(prefix="/benchmark", tags=["Retrospective benchmark"])

    def located():
        return next((Path(p) for p in sources if Path(p).exists()), None)

    def frame():
        path = located()
        if path is None:
            raise HTTPException(404, "Retrospective forecasts are not available on this machine")
        return cohort(str(path), path.stat().st_mtime_ns), path

    def protected_2024():
        try:
            directory, manifest = active_release(runtime)
            decision = json.loads((directory / "decision.json").read_text())
        except (OSError, ValueError, KeyError):
            return None
        primary = decision["sensitivity"]["primary"]
        return {
            "release_id": manifest["release_id"],
            "fit_cutoff": manifest["fit_cutoff"],
            "created_at": manifest["created_at"],
            "selected": decision["selected"],
            "lightgbm_wape_percent": decision["primary_wape_percent"],
            "ridge_wape_percent": decision["reference_wape_percent"],
            "interval_coverage": decision["interval_coverage"]["overall"],
            "paired_95_ci": decision["paired_95_ci"],
            "gates": decision["gates"],
            "lightgbm_point": primary["point_metrics"],
            "ridge_point": primary["reference_metrics"],
        }

    @router.get("/summary")
    def summary():
        path = located()
        local = sources[0].parent / "summary.json"
        if local.exists():
            value, origin = json.loads(local.read_text()), "local benchmark run"
        elif record.exists():
            value, origin = json.loads(record.read_text())["summary"], "committed evidence record"
        else:
            value, origin = None, None
        monthly = period = horizons = None
        if path is not None:
            data = frame()[0]
            period = [data.target_ts_utc.min().isoformat(), data.target_ts_utc.max().isoformat()]
            horizons = sorted(data.horizon_hours.unique().tolist())
        if path is not None and path == sources[0]:
            monthly = monthly_wape(str(path), path.stat().st_mtime_ns)
        return {
            "summary": value,
            "summary_source": origin,
            "monthly_aggregate_wape_percent": monthly,
            "forecasts_available": path is not None,
            "forecasts_are_sample": path is not None and path != sources[0],
            "forecast_period": period,
            "horizons_available": horizons,
            "protected_2024": protected_2024(),
        }

    @router.get("/series")
    def series(
        region_code: str = Query(pattern=REGION),
        start: str = Query(description="First target hour, ISO timestamp"),
        end: str = Query(description="Exclusive last target hour, ISO timestamp"),
        horizon_hours: int = Query(24, ge=1, le=24),
    ):
        data, path = frame()
        try:
            begin, finish = pd.Timestamp(start), pd.Timestamp(end)
        except ValueError as exc:
            raise HTTPException(422, "Invalid start or end timestamp") from exc
        if begin.tzinfo is None or finish.tzinfo is None:
            raise HTTPException(422, "Timestamps need an explicit UTC offset")
        if not pd.Timedelta(0) < finish - begin <= pd.Timedelta(days=92):
            raise HTTPException(422, "Choose an ordered period of at most 92 days")
        available = sorted(data.horizon_hours.unique().tolist())
        if horizon_hours not in available:
            raise HTTPException(404, f"Horizon not in this file; available: {available}")
        rows = data.loc[
            data.region_code.eq(region_code)
            & data.horizon_hours.eq(horizon_hours)
            & data.target_ts_utc.ge(begin)
            & data.target_ts_utc.lt(finish)
        ].sort_values("target_ts_utc")
        scores = {m: point_scores(rows, m) for m in MODELS} if len(rows) else {}
        for m in ["lightgbm", "chronos2"]:
            if len(rows):
                scores[m]["interval"] = interval_scores(
                    rows.assign(lower_mw=rows[f"{m}_lower"], upper_mw=rows[f"{m}_upper"])
                )
        return {
            "source": path.name,
            "scores": scores,
            "rows": records(rows),
        }

    return router
