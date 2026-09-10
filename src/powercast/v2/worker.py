"""Hourly single-host worker. Wall-clock origins cannot be reconstructed after downtime."""

import json
import signal
import time

import joblib
import numpy as np
import pandas as pd

from powercast.v2.data import attach_calendar
from powercast.v2.evidence import predict_package
from powercast.v2.features import origin_features
from powercast.v2.metrics import add_intervals
from powercast.v2.protocol import origin, protocol, stamp
from powercast.v2.registry import active_release
from powercast.v2.runtime import LiveStore, identity, records, runtime_path
from powercast.v2.sources import archive_weather, calendar_asof, fetch_demand, prepare_calendar


def live_context(store, issue, regions, root):
    start, end = issue - pd.Timedelta(hours=169), issue + pd.Timedelta(hours=24)
    grid = pd.MultiIndex.from_product(
        [regions, pd.date_range(start, end, freq="h")], names=["region_code", "target_ts_utc"]
    ).to_frame(index=False)
    observations = store.observations(start, issue - pd.Timedelta(hours=2), asof=issue)
    frame = grid.merge(
        observations[["region_code", "target_ts_utc", "target_load_mw"]],
        on=["region_code", "target_ts_utc"],
        how="left",
        validate="one_to_one",
    )
    return attach_calendar(frame, calendar_asof(root, issue)), observations


def residuals(store, issue, release_id):
    with store.connect() as db:
        saved = db.execute(
            "SELECT payload FROM forecasts WHERE origin>=? AND origin<? AND release_id=?",
            ((issue - pd.Timedelta(days=92)).isoformat(), issue.isoformat(), release_id),
        ).fetchall()
    if not saved:
        return None
    rows = pd.DataFrame([p for raw in saved for p in json.loads(raw[0])["predictions"]])
    for column in ["origin_ts_utc", "target_ts_utc"]:
        rows[column] = pd.to_datetime(rows[column], utc=True)
    actual = store.observations(
        rows.target_ts_utc.min(), issue - pd.Timedelta(hours=2), asof=issue, first=True
    )
    rows = rows.drop(columns=["target_load_mw", "eligible"], errors="ignore").merge(
        actual[["region_code", "target_ts_utc", "target_load_mw", "retrieved"]],
        on=["region_code", "target_ts_utc"],
        how="left",
        validate="many_to_one",
    )
    rows["actual_available_ts_utc"] = pd.to_datetime(rows.retrieved, utc=True)
    rows["eligible"] = rows.target_load_mw.notna()
    return rows


class Worker:
    def __init__(self, root=None):
        self.root = root or runtime_path()
        self.store = LiveStore(self.root / "live.sqlite3")
        self.stopped = False
        self.loaded_id = None
        self.package = None
        self.seed = None

    def ingest(self):
        now = pd.Timestamp(stamp())
        # Persist the scheduled attempt before I/O. archive_download owns the bounded
        # HTTP retries; a failed job must not restart those retries on every tick.
        self.store.state("last_fetch_hour", now.floor("h").isoformat())
        try:
            _, audit = fetch_demand(root=self.root)
            self.store.attempt(now.floor("h"), "source", "ingested", json.dumps(audit))
            self.store.evaluate()
            self.store.state("last_successful_fetch_hour", now.floor("h").isoformat())
        except Exception as exc:
            self.store.attempt(now.floor("h"), "source", "ingest_failed", str(exc))
            return
        if (
            self.store.state("revision_date") != str(now.date())
            and self.store.state("last_successful_fetch_hour") == now.floor("h").isoformat()
        ):
            self.store.state("revision_date", str(now.date()))
            try:
                fetch_demand(
                    start=now.floor("D") - pd.Timedelta(days=60),
                    end=now.floor("h"),
                    consolidated=True,
                    root=self.root,
                )
                self.store.evaluate()
            except Exception as exc:
                self.store.attempt(now.floor("h"), "source", "revision_fetch_failed", str(exc))
        for key, refresh in [
            ("calendar_date", prepare_calendar),
            ("weather_date", archive_weather),
        ]:
            if self.store.state(key) != str(now.date()):
                self.store.state(key, str(now.date()))
                try:
                    refresh(self.root)
                except Exception as exc:
                    self.store.attempt(now.floor("h"), "source", key + "_failed", str(exc))

    def issue(self, issue, *, now=None):
        issue = origin(issue)
        now = pd.Timestamp(now or stamp())
        if (
            not 0
            <= (now - issue).total_seconds()
            <= protocol()["operations"]["forecast_deadline_seconds"]
        ):
            for region in protocol()["regions"]:
                self.store.attempt(
                    issue, region, "missed", "Origin outside real issuance window; no backdating"
                )
            return []
        try:
            directory, manifest = active_release(self.root)
            if pd.Timestamp(manifest["created_at"]) >= issue:
                raise ValueError("Release was not packaged before this origin")
            if pd.Timestamp(manifest["fit_cutoff"]) > issue:
                raise ValueError("Release parameters were not available at origin")
            if not self.store.state("pilot_started"):
                self.store.state("pilot_started", issue.isoformat())
            if self.loaded_id != manifest["release_id"]:
                self.package = joblib.load(directory / "models.joblib")
                self.seed = pd.read_parquet(directory / "calibration.parquet")
                self.loaded_id = manifest["release_id"]
            hourly, vintages = live_context(self.store, issue, manifest["regions"], self.root)
            features = origin_features(hourly, issue, manifest["regions"])
            history = residuals(self.store, issue, self.loaded_id)
            if history is not None:
                history = pd.concat([self.seed, history], ignore_index=True)
            else:
                history = self.seed
        except Exception as exc:
            for region in protocol()["regions"]:
                self.store.attempt(issue, region, "failed", str(exc))
            return []
        saved = []
        for region in manifest["regions"]:
            try:
                rows = features.loc[features.region_code.eq(region)].copy()
                if len(rows) != 24 or not rows.input_eligible.all():
                    raise ValueError(
                        "Missing/stale complete input history under the two-hour contract"
                    )
                package = self.package
                context = hourly
                if package["specification"]["family"] == "classical":
                    package = {**package, "models": {region: package["models"][region]}}
                    model = package["models"][region]
                    available = self.store.observations(
                        model["training"].index.max(), issue - pd.Timedelta(hours=2), asof=issue
                    )
                    context = available.loc[available.region_code.eq(region)]
                predicted = predict_package(package, context, feature_rows=rows)
                if not np.isfinite(predicted.prediction_mw).all():
                    raise ValueError("Incomplete model predictions")
                predicted = add_intervals(predicted, history)
                if (pd.Timestamp(stamp()) - issue).total_seconds() > 60:
                    raise ValueError("Forecast computation exceeded the live issuance deadline")
                # Actuals and eligibility are evaluation concepts, not part of an issued curve.
                points = predicted.drop(columns=["target_load_mw", "eligible", "year"])
                snapshot = vintages.loc[vintages.region_code.eq(region)]
                payload = {
                    "run_id": identity(
                        {
                            "origin": issue.isoformat(),
                            "region": region,
                            "release_id": self.loaded_id,
                        }
                    ),
                    "origin_ts_utc": issue.isoformat(),
                    "issued_at": stamp(),
                    "region_code": region,
                    "release_id": self.loaded_id,
                    "mode": manifest["status"],
                    "input_id": identity(records(snapshot)),
                    "latest_load_hour_utc": snapshot.target_ts_utc.max().isoformat(),
                    "latest_retrieval": snapshot.retrieved.max(),
                    "predictions": records(points),
                    "history": records(snapshot[["target_ts_utc", "target_load_mw"]]),
                }
                saved.append(self.store.save(payload))
            except Exception as exc:
                self.store.attempt(issue, region, "failed", str(exc))
        return saved

    def tick(self, now=None):
        now = pd.Timestamp(now or stamp())
        hour = now.floor("h")
        previous = self.store.state("last_origin")
        if previous:
            for missed in pd.date_range(
                pd.Timestamp(previous) + pd.Timedelta(hours=1),
                hour - pd.Timedelta(hours=1),
                freq="h",
            ):
                for region in protocol()["regions"]:
                    self.store.attempt(
                        missed, region, "missed", "Worker unavailable at scheduled origin"
                    )
        if previous != hour.isoformat():
            self.issue(hour, now=now)
            self.store.state("last_origin", hour.isoformat())
        if now.minute >= 50 and self.store.state("last_fetch_hour") != hour.isoformat():
            self.ingest()
        self.store.state("heartbeat", now.isoformat())

    def run(self):
        import fcntl

        def stop(signum, frame):
            self.stopped = True

        with (self.root / "worker.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGINT, stop)
            self.store.state("worker_started", stamp())
            while not self.stopped:
                try:
                    self.tick()
                except Exception as exc:
                    self.store.attempt(
                        pd.Timestamp(stamp()).floor("h"), "source", "worker_error", str(exc)
                    )
                time.sleep(1)
            self.store.state("worker_stopped", stamp())
