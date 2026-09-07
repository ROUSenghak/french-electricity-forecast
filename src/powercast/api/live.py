"""Read-only live and v2 scientific evidence endpoints; replay remains independent."""

import json
import sqlite3
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from powercast.v2.protocol import ROOT, origin
from powercast.v2.registry import active_release
from powercast.v2.runtime import LiveStore, records


def live_router(
    root, evidence=ROOT, geometry_path=Path("artifacts/control_tower/experiments/map.json")
):
    router = APIRouter(prefix="/live", tags=["Live shadow pilot"])

    def store():
        return LiveStore(root / "live.sqlite3")

    @router.get("/catalog")
    def catalogue():
        try:
            _, manifest = active_release(root)
            return {"active_release": manifest, "mode": "live_shadow"}
        except (OSError, ValueError, KeyError) as exc:
            return {
                "active_release": None,
                "mode": "live_shadow",
                "status": "no_verified_active_release",
                "detail": str(exc),
            }

    @router.get("/health")
    def health():
        return store().health()

    @router.get("/forecasts/latest")
    def latest(region: str | None = Query(None, pattern="^(11|24|27|28|32|44|52|53|75|76|84|93)$")):
        return store().latest(region, 1 if region else 12)

    @router.get("/forecasts/{run_id}")
    def details(run_id: str):
        result = store().get(run_id)
        if result is None:
            raise HTTPException(404, "Issued live forecast not found")
        return result

    @router.get("/forecasts/{run_id}/evaluations")
    def evaluations(run_id: str):
        return store().evaluations(run_id)

    @router.get("/research/catalog")
    def research_catalog():
        manifests = []
        for path in sorted((evidence / "predictions").glob("*/manifest.json")):
            value = json.loads(path.read_text())
            manifests.append({"name": path.parent.name, **value})
        final = evidence / "final_2024/decision.json"
        return {
            "protocol": "regional_release_v2",
            "availability_hours": 2,
            "development_years": [2021, 2022, 2023],
            "candidates": manifests,
            "final_evaluation": json.loads(final.read_text()) if final.exists() else None,
            "frozen": (evidence / "freeze.json").exists(),
        }

    @router.get("/research/search")
    def search():
        ridge = evidence / "ridge_trials.json"
        lightgbm = evidence / "lightgbm_trials.csv"
        freeze = evidence / "freeze.json"
        progress = []
        database = evidence / "optuna.sqlite3"
        if database.exists():
            with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as connection:
                progress = records(
                    pd.read_sql_query(
                        "SELECT t.number,t.state,t.datetime_start,t.datetime_complete,v.value "
                        "FROM trials t LEFT JOIN trial_values v ON t.trial_id=v.trial_id "
                        "ORDER BY t.number",
                        connection,
                    )
                )
        return {
            "lightgbm_progress": progress,
            "ridge": json.loads(ridge.read_text()) if ridge.exists() else [],
            "lightgbm": records(pd.read_csv(lightgbm)) if lightgbm.exists() else [],
            "comparisons": json.loads(freeze.read_text())["comparisons"] if freeze.exists() else [],
        }

    @router.get("/research/curve")
    def curve(
        candidate: str,
        year: int = Query(2023, ge=2021, le=2024),
        origin_ts_utc: str = "2023-01-10T00:00:00Z",
    ):
        if candidate not in {p.name for p in (evidence / "predictions").glob("*") if p.is_dir()}:
            raise HTTPException(404, "Unknown completed candidate")
        try:
            issue = origin(origin_ts_utc)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if year == 2024:
            decision = evidence / "final_2024/decision.json"
            if not decision.exists() or candidate != json.loads(decision.read_text())["selected"]:
                raise HTTPException(404, "Final evidence is unavailable for this candidate")
            paths = [evidence / "final_2024/chosen/predictions.parquet"]
        else:
            paths = sorted((evidence / "predictions" / candidate).glob(f"{year}_h*.parquet"))
        if not paths:
            raise HTTPException(404, "No completed predictions")
        rows = pd.concat(
            [pd.read_parquet(p, filters=[("origin_ts_utc", "==", issue)]) for p in paths],
            ignore_index=True,
        )
        return records(rows)

    @router.get("/research/diagnostics")
    def diagnostic(
        candidate: str,
        dimension: str = Query(
            "horizon_hours", pattern="^(region_code|horizon_hours|year|season|week)$"
        ),
        final: bool = False,
    ):
        base = evidence / "final_2024/chosen" if final else evidence / "diagnostics" / candidate
        if not final and candidate not in {
            p.name for p in (evidence / "predictions").glob("*") if p.is_dir()
        }:
            raise HTTPException(404, "Unknown candidate")
        path = base / f"by_{dimension}.csv"
        return records(pd.read_csv(path)) if path.exists() else []

    @router.get("/geography")
    def geography():
        path = geometry_path
        if not path.exists():
            raise HTTPException(404, "Regional geometry unavailable")
        return json.loads(path.read_text())

    @router.get("/research/distribution")
    def distribution(
        candidate: str,
        kind: str = Query(
            "residual_quantiles",
            pattern="^(residual_quantiles|residual_autocorrelation|intervals_by_region_code|intervals_by_horizon_hours)$",
        ),
        final: bool = False,
    ):
        if candidate not in {p.name for p in (evidence / "predictions").glob("*") if p.is_dir()}:
            raise HTTPException(404, "Unknown candidate")
        base = evidence / "final_2024/chosen" if final else evidence / "diagnostics" / candidate
        path = base / f"{kind}.csv"
        return records(pd.read_csv(path, dtype={"region_code": str})) if path.exists() else []

    return router
