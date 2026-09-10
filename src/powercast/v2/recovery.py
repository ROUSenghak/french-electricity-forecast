"""Single-host study ownership, observable progress and audited SQLite recovery."""

import fcntl
import json
import os
import sqlite3
import threading
from contextlib import contextmanager

from powercast.data.manifest import write_json_atomic
from powercast.v2.protocol import ROOT, stamp


def study_status(output=ROOT):
    """Do not mistake an abandoned Optuna RUNNING row for a live process."""
    path = output / "study_status.json"
    value = json.loads(path.read_text()) if path.exists() else {"state": "not_started"}
    lock = output / "lightgbm.lock"
    owned = False
    if lock.exists():
        with lock.open("r") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(stream, fcntl.LOCK_UN)
            except BlockingIOError:
                owned = True
    value["lock_held"] = owned
    value["observed_at"] = stamp()
    if value.get("state") == "running" and not owned:
        value["state"] = "interrupted"
    elif owned:
        value["state"] = "running"
    database = output / "optuna.sqlite3"
    if database.exists():
        with sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True) as db:
            value["trial_counts"] = dict(
                db.execute("SELECT state, COUNT(*) FROM trials GROUP BY state").fetchall()
            )
        if value["trial_counts"].get("RUNNING") and not owned:
            value["state"] = "interrupted"
    return value


@contextmanager
def study_owner(output=ROOT):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "lightgbm.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another LightGBM study owns this directory") from exc
        stopped = threading.Event()
        mutex = threading.Lock()
        value = {"state": "running", "pid": os.getpid(), "started_at": stamp()}

        def update(**details):
            with mutex:
                value.update(details)
                value["heartbeat_at"] = stamp()
                write_json_atomic(value, output / "study_status.json")

        def heartbeat():
            while not stopped.wait(15):
                update()

        update(stage="preflight")
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield update
        except BaseException as exc:
            update(
                state="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        else:
            update(state="complete", finished_at=stamp())
        finally:
            stopped.set()
            thread.join(timeout=20)
            fcntl.flock(stream, fcntl.LOCK_UN)


def recover_trials(study, output, *, recover_interrupted=False):
    """Call only while holding study_owner. Retry exact parameters, retain failed attempts."""
    from optuna.trial import TrialState

    abandoned = [t for t in study.trials if t.state == TrialState.RUNNING]
    if not abandoned:
        return []
    if not recover_interrupted:
        raise RuntimeError(
            "Interrupted trials exist. Confirm no legacy trainer is active, then use "
            "lightgbm --recover-interrupted to back up and retry their parameters."
        )
    backups = output / "study_backups"
    backups.mkdir(exist_ok=True)
    token = stamp().replace(":", "").replace("+", "_")
    backup = backups / f"optuna_{token}.sqlite3"
    with sqlite3.connect(output / "optuna.sqlite3") as source:
        with sqlite3.connect(backup) as destination:
            source.backup(destination)
            if destination.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Study backup failed integrity validation")
    audit = {
        "at": stamp(),
        "backup": str(backup),
        "interrupted_trials": [{"number": t.number, "parameters": t.params} for t in abandoned],
        "action": "Preserve interrupted attempts as FAIL and enqueue exact parameters",
    }
    # Write intent before mutation, so an interruption remains auditable.
    write_json_atomic(audit, backups / f"recovery_{token}.json")
    for trial in abandoned:
        # Queue first: a crash between these operations is reconciled by retry_of below.
        if not any(t.user_attrs.get("retry_of") == trial.number for t in study.trials):
            study.enqueue_trial(trial.params, user_attrs={"retry_of": trial.number})
        study.tell(trial.number, state=TrialState.FAIL)
    return [t.number for t in abandoned]
