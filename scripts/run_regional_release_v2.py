"""Resume the complete frozen-protocol pipeline; persist status after every stage."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from powercast.data.manifest import write_json_atomic
from powercast.v2.protocol import ROOT, stamp
from powercast.v2.runtime import runtime_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-current-studies", action="store_true")
    parser.add_argument("--runtime", type=Path, default=runtime_path())
    parser.add_argument("--study-pid", type=int)
    parser.add_argument("--baseline-pid", type=int)
    args = parser.parse_args()
    args.runtime.mkdir(parents=True, exist_ok=True)
    lock = (args.runtime / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ROOT.mkdir(parents=True, exist_ok=True)
    status_path = ROOT / "pipeline_status.json"
    logs = args.runtime / "pipeline_logs"
    logs.mkdir(parents=True, exist_ok=True)
    history = []
    if status_path.exists():
        history = json.loads(status_path.read_text()).get("history", [])

    def status(stage, state, detail=None):
        value = {"at": stamp(), "stage": stage, "state": state, "detail": detail}
        history.append(value)
        write_json_atomic(
            {
                **value,
                "history": history,
                "seven_day_observation": "Requires actual elapsed operation; never simulated",
            },
            status_path,
        )
        print(json.dumps(value), flush=True)

    def run(stage, command):
        status(stage, "running")
        with (logs / f"{stage}.log").open("a") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            status(stage, "failed", f"Exit {result.returncode}; inspect {logs / (stage + '.log')}")
            raise RuntimeError(f"Stage failed: {stage}")
        status(stage, "complete")

    python = sys.executable
    cli = [python, "-W", "ignore", "-u", "-m", "powercast.v2.cli", "--runtime", str(args.runtime)]
    if args.wait_for_current_studies:
        status("development_studies", "waiting_for_running_jobs")
        required = [
            ROOT / "lightgbm_finalists.json",
            ROOT / "ridge_finalists.json",
            ROOT / "baselines_complete.json",
        ]
        while not all(p.exists() for p in required):
            for pid, artifact in [(args.study_pid, required[0]), (args.baseline_pid, required[2])]:
                if pid and not artifact.exists():
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError as exc:
                        status(
                            "development_studies",
                            "failed",
                            f"Process {pid} exited before {artifact}",
                        )
                        raise RuntimeError("A monitored study exited without completion") from exc
            current = json.loads(status_path.read_text())
            current["last_checked_at"] = stamp()
            current["waiting_for"] = [str(p) for p in required if not p.exists()]
            write_json_atomic(current, status_path)
            time.sleep(30)
    else:
        for stage in ["prepare", "ridge", "lightgbm", "classical", "weather"]:
            run(stage, [*cli, stage])
    for stage in ["complete", "diagnostics"]:
        run(stage, [*cli, stage])
    run(
        "scientific_and_operational_checks",
        [
            python,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "tests/models/test_release_v2.py",
            "tests/models/test_live_v2.py",
            "tests/models/test_release_execution_v2.py",
            "-q",
        ],
    )
    run("freeze", [*cli, "freeze"])
    run("final", [*cli, "final"])
    run(
        "final_model_card",
        [python, "-c", "from powercast.v2.report import model_card; model_card()"],
    )
    run("refresh_live_inputs", [*cli, "bootstrap"])
    run("refit", [*cli, "refit"])
    # This is the explicitly requested initial shadow activation, never automatic promotion
    # of a later model or authorization for demand-control decisions.
    releases = args.runtime / "registry/releases"
    candidates = [json.loads(p.read_text()) for p in releases.glob("*/manifest.json")]
    selected = max(candidates, key=lambda x: x["created_at"])
    run("activate_initial_shadow", [*cli, "activate", selected["release_id"]])
    run("backup", [*cli, "backup", str(args.runtime / "backups" / (pd_stamp() + ".sqlite3"))])
    status(
        "prospective_pilot",
        "observing",
        "Verified release activated. Hourly worker must remain running; "
        "seven actual days are required.",
    )


def pd_stamp():
    return stamp().replace(":", "").replace("+", "_")


if __name__ == "__main__":
    main()
