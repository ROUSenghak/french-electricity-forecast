"""Historical forecast API. Run with uvicorn powercast.api.app:app."""

import hashlib
import json
import logging
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat
from pydantic_settings import BaseSettings, SettingsConfigDict

from powercast.api.benchmark import benchmark_router
from powercast.api.experiments import experiment_router
from powercast.api.exploration import exploration_router
from powercast.api.live import live_router
from powercast.data.manifest import sha256_file
from powercast.serving.regional_ridge import (
    load_bundle,
    origin_features,
    predict_models,
    utc_origin,
)
from powercast.serving.replay_data import available_origins, validate_frame
from powercast.v2.runtime import runtime_path

LOGGER = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="POWERCAST_")
    bundle: Path = Path("artifacts/regional_ridge/ile_de_france_2023")
    replay: Path = Path("artifacts/control_tower/replay")
    run_db: Path = Path("artifacts/control_tower/runs.sqlite3")
    experiments: Path = Path("artifacts/control_tower/experiments")
    live_runtime: Path = Field(default_factory=runtime_path)
    release_evidence: Path = Path("artifacts/regional_release_v2")
    geography: Path | None = None
    # Full retrospective benchmark output first; the committed two-horizon sample is the fallback.
    benchmark: list[Path] = [
        Path("artifacts/chronos2/predictions.parquet"),
        Path("data/sample/retrospective_forecasts.parquet"),
    ]
    benchmark_record: Path = Path("docs/chronos2_evidence.json")


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    region_code: str = "11"
    origin_ts_utc: str


class HourlyPrediction(BaseModel):
    region_code: str
    origin_ts_utc: AwareDatetime
    target_ts_utc: AwareDatetime
    horizon_hours: int = Field(ge=1, le=24)
    prediction_mw: FiniteFloat
    target_load_mw: FiniteFloat | None
    error_mw: FiniteFloat | None


class Observation(BaseModel):
    target_ts_utc: AwareDatetime
    target_load_mw: FiniteFloat | None


class Metrics(BaseModel):
    observed_hours: int
    expected_hours: int
    mae_mw: FiniteFloat | None
    rmse_mw: FiniteFloat | None
    bias_mw: FiniteFloat | None
    wape_percent: FiniteFloat | None


class ForecastRun(BaseModel):
    run_id: str
    mode: str
    created_at_utc: AwareDatetime
    origin_ts_utc: AwareDatetime
    region_code: str
    model_id: str
    data_id: str
    service_id: str
    input_id: str
    latest_load_hour_utc: AwareDatetime
    load_age_hours_at_origin: int
    runtime_seconds: FiniteFloat
    predictions: list[HourlyPrediction] = Field(min_length=24, max_length=24)
    history: list[Observation]
    metrics: Metrics


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def scores(actual, predicted):
    """Same error definitions as the benchmark; denominator is observed matched hours."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    error = predicted[valid] - actual[valid]
    denominator = float(np.abs(actual[valid]).sum())
    return {
        "observed_hours": int(valid.sum()),
        "expected_hours": len(actual),
        "mae_mw": float(np.abs(error).mean()) if len(error) else None,
        "rmse_mw": float(np.sqrt(np.square(error).mean())) if len(error) else None,
        "bias_mw": float(error.mean()) if len(error) else None,
        "wape_percent": float(np.abs(error).sum() / denominator * 100) if denominator else None,
    }


class RunStore:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, "
                "created_at_utc TEXT, origin TEXT, status TEXT, detail TEXT)"
            )

    @contextmanager
    def connect(self, *, timeout=15):
        db = sqlite3.connect(self.path, timeout=timeout)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, run_id):
        with self.connect() as db:
            row = db.execute("SELECT payload FROM runs WHERE id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, payload):
        """Persist a run and its success audit together; return the winning saved version."""
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                (payload["run_id"], json.dumps(payload, allow_nan=False)),
            )
            saved = json.loads(
                db.execute(
                    "SELECT payload FROM runs WHERE id = ?", (payload["run_id"],)
                ).fetchone()[0]
            )
            self._write_attempt(db, saved["origin_ts_utc"], "success", saved["run_id"])
        # Exiting connect commits both writes. An insert or commit error rolls them back.
        return saved

    @staticmethod
    def _write_attempt(db, origin, status, detail):
        db.execute(
            "INSERT INTO attempts(created_at_utc, origin, status, detail) VALUES (?, ?, ?, ?)",
            (pd.Timestamp.now(tz="UTC").isoformat(), origin, status, detail),
        )

    def attempt(self, origin, status, detail):
        with self.connect() as db:
            self._write_attempt(db, origin, status, detail)

    def recent(self, limit=50):
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM runs ORDER BY rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {
                k: value[k]
                for k in ("run_id", "created_at_utc", "origin_ts_utc", "region_code", "model_id")
            }
            for (raw,) in rows
            for value in [json.loads(raw)]
        ]

    def health(self):
        """Check storage writes on each call without retaining a probe or audit record."""
        with self.connect(timeout=1) as db:
            db.execute("BEGIN IMMEDIATE")
            self._write_attempt(db, "readiness", "success", "Write probe; always rolled back")
            db.rollback()
            count = db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            attempts = db.execute(
                "SELECT created_at_utc, origin, status, detail "
                "FROM attempts ORDER BY id DESC LIMIT 10"
            ).fetchall()
        return {
            "saved_runs": count,
            "recent_attempts": [
                dict(zip(("created_at_utc", "origin", "status", "detail"), row, strict=True))
                for row in attempts
            ],
        }


class ReplayService:
    def __init__(self, settings):
        self.models, self.manifest = load_bundle(settings.bundle)
        self.model_id = sha256_file(settings.bundle / "manifest.json")
        self.metadata = json.loads((settings.replay / "manifest.json").read_text())
        self.data_id = sha256_file(settings.replay / "hourly.parquet")
        if (
            self.metadata.get("format_version") != 1
            or self.metadata.get("mode") != "historical_development_replay"
        ):
            raise ValueError("Unsupported replay snapshot")
        if (
            self.metadata["hourly_sha256"] != self.data_id
            or self.metadata["bundle_id"] != self.model_id
        ):
            raise ValueError("Replay integrity or bundle identity mismatch")
        self.frame = pd.read_parquet(settings.replay / "hourly.parquet")
        validate_frame(self.frame, self.manifest["region_code"])
        self.origins = available_origins(self.frame, self.manifest)
        if not self.origins:
            raise ValueError("Replay snapshot has no usable forecast origins")
        self.origin_set = set(self.origins)
        self.store = RunStore(settings.run_db)
        # Threadpool limits affect the process; serialize this small baseline's inference.
        self.lock = threading.Lock()
        self.service_id = hashlib.sha256(
            (
                sha256_file(Path(__file__))
                + sha256_file(Path(__file__).parents[1] / "serving/regional_ridge.py")
            ).encode()
        ).hexdigest()

    def forecast(self, request):
        started = time.perf_counter()
        origin = utc_origin(request.origin_ts_utc)
        if request.region_code != self.manifest["region_code"]:
            raise ValueError("No model is loaded for this region")
        if origin not in self.origin_set:
            raise ValueError(
                "Origin is outside the replay catalogue or has missing required history"
            )
        with self.lock:
            features = origin_features(self.frame, origin, request.region_code)
            input_id = hashlib.sha256(
                features.to_json(orient="split", date_format="iso").encode()
            ).hexdigest()
            run_id = hashlib.sha256(
                f"{self.model_id}:{self.data_id}:{self.service_id}:{input_id}".encode()
            ).hexdigest()
            saved = self.store.get(run_id)
            if saved:
                return self.store.save(saved)
            predictions = predict_models(self.models, features)
        # Actuals are joined only AFTER prediction, for explicitly retrospective evaluation.
        predictions = predictions.merge(
            self.frame[["target_ts_utc", "target_load_mw"]],
            on="target_ts_utc",
            validate="one_to_one",
        )
        predictions["error_mw"] = predictions.prediction_mw - predictions.target_load_mw
        history = self.frame.loc[
            self.frame.target_ts_utc.ge(origin - pd.Timedelta(hours=48))
            & self.frame.target_ts_utc.lt(origin),
            ["target_ts_utc", "target_load_mw"],
        ]
        payload = {
            "run_id": run_id,
            "mode": "historical_development_replay",
            "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "origin_ts_utc": origin.isoformat(),
            "region_code": request.region_code,
            "model_id": self.model_id,
            "data_id": self.data_id,
            "service_id": self.service_id,
            "input_id": input_id,
            "latest_load_hour_utc": (origin - pd.Timedelta(hours=1)).isoformat(),
            "load_age_hours_at_origin": 1,
            "runtime_seconds": round(time.perf_counter() - started, 4),
            "predictions": records(predictions),
            "history": records(history),
            "metrics": scores(predictions.target_load_mw, predictions.prediction_mw),
        }
        return self.store.save(payload)


def create_app(settings=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = None
        app.state.startup_error = None
        try:
            app.state.service = ReplayService(settings)
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            # Optional archive: the application works without it.
            LOGGER.warning("Legacy Ridge replay unavailable: %s", exc)
            app.state.startup_error = str(exc)
        yield

    app = FastAPI(title="Powercast Control Tower", version="0.1.0", lifespan=lifespan)
    app.include_router(experiment_router(settings.experiments))
    app.include_router(
        live_router(
            settings.live_runtime,
            settings.release_evidence,
            settings.geography or settings.experiments / "map.json",
        )
    )
    app.include_router(exploration_router(settings.live_runtime, settings.release_evidence))
    app.include_router(
        benchmark_router(settings.benchmark, settings.benchmark_record, settings.live_runtime)
    )

    @app.get("/health/application")
    def application_ready():
        # The interface must open even if an optional archive or active release is absent.
        return {"status": "ready", "mode": "control_tower", "legacy_replay_required": False}

    @app.get("/capabilities")
    def capabilities():
        from powercast.v2.amendment import final_directory

        return {
            "legacy_replay": app.state.service is not None,
            "legacy_replay_detail": app.state.startup_error,
            "live_storage": (settings.live_runtime / "live.sqlite3").exists(),
            "release_configured": (settings.live_runtime / "registry/active.json").exists(),
            "final_evidence": (
                final_directory(settings.release_evidence) / "decision.json"
            ).exists(),
            "geography": (settings.geography or settings.experiments / "map.json").exists(),
            "retrospective_forecasts": any(path.exists() for path in settings.benchmark),
        }

    @app.exception_handler(sqlite3.Error)
    async def storage_error(request, exc):
        LOGGER.error("Run storage unavailable", exc_info=exc)
        return JSONResponse(status_code=503, content={"detail": "Run storage unavailable"})

    def record_failed_attempt(instance, origin, status, detail):
        try:
            instance.store.attempt(origin, status, detail)
        except sqlite3.Error:
            LOGGER.exception("Could not record %s attempt for origin %s", status, origin)

    def service():
        if app.state.service is None:
            raise HTTPException(
                503, "Replay unavailable: check bundle, snapshot and API startup logs"
            )
        return app.state.service

    @app.get("/health/live")
    def live():
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready():
        instance = service()
        try:
            health = instance.store.health()
        except sqlite3.Error as exc:
            raise HTTPException(503, "Run storage unavailable") from exc
        return {
            "status": "ready",
            "mode": "historical_development_replay",
            "model_id": instance.model_id,
            **health,
        }

    @app.get("/catalog")
    def catalog():
        instance = service()
        return {
            "region_code": instance.manifest["region_code"],
            "region_name": instance.metadata["region_name"],
            "model": instance.manifest["model"],
            "alpha": instance.manifest["alpha"],
            "fit_origin_ts_utc": instance.manifest["fit_origin_ts_utc"],
            "model_id": instance.model_id,
            "origins": [o.isoformat() for o in instance.origins],
            "snapshot": instance.metadata,
        }

    @app.post("/forecasts", response_model=ForecastRun)
    def forecast(request: ForecastRequest):
        instance = service()
        try:
            result = instance.forecast(request)
        except (ValueError, TypeError) as exc:
            record_failed_attempt(instance, request.origin_ts_utc, "rejected", str(exc))
            raise HTTPException(422, str(exc)) from exc
        except sqlite3.Error as exc:
            LOGGER.exception("Forecast storage failed")
            record_failed_attempt(
                instance, request.origin_ts_utc, "failed", "Run storage unavailable"
            )
            raise HTTPException(503, "Run storage unavailable") from exc
        except Exception as exc:
            LOGGER.exception("Forecast failed")
            record_failed_attempt(
                instance, request.origin_ts_utc, "failed", "Forecast failed; inspect API logs"
            )
            raise HTTPException(503, "Forecast failed; inspect API logs") from exc
        return result

    @app.get("/runs")
    def runs(limit: int = Query(default=50, ge=1, le=200)):
        return service().store.recent(limit)

    @app.get("/runs/{run_id}", response_model=ForecastRun)
    def run(run_id: str):
        result = service().store.get(run_id)
        if result is None:
            raise HTTPException(404, "Saved run not found")
        return result

    return app


app = create_app()
