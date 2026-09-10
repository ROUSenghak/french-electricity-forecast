"""Resume development by default; release transitions require --through release."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from powercast.data.manifest import write_json_atomic
from powercast.v2.protocol import REPORTS, ROOT, stamp
from powercast.v2.runtime import runtime_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-current-studies", action="store_true")
    parser.add_argument("--runtime", type=Path, default=runtime_path())
    parser.add_argument("--study-pid", type=int)
    parser.add_argument("--baseline-pid", type=int)
    parser.add_argument(
        "--through", choices=["development", "evaluation", "release"], default="development"
    )
    parser.add_argument(
        "--resume-release",
        action="store_true",
        help="Verify an existing freeze and resume without development tuning",
    )
    parser.add_argument(
        "--start-pilot",
        action="store_true",
        help="Run the shadow worker after packaging and activation",
    )
    parser.add_argument("--recover-interrupted", action="store_true")
    parser.add_argument(
        "--wait-for-final-pid",
        type=int,
        help="Attach orchestration to an already running frozen final evaluation",
    )
    args = parser.parse_args()
    if args.resume_release and args.through == "development":
        parser.error("--resume-release requires --through evaluation or release")
    if args.start_pilot and args.through != "release":
        parser.error("--start-pilot requires --through release")
    if args.wait_for_final_pid and not args.resume_release:
        parser.error("--wait-for-final-pid requires --resume-release")
    args.runtime.mkdir(parents=True, exist_ok=True)
    lock = (args.runtime / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    ROOT.mkdir(parents=True, exist_ok=True)
    status_path = ROOT / "pipeline_status.json"
    logs = args.runtime / "pipeline_logs"
    logs.mkdir(parents=True, exist_ok=True)
    history = []
    report_directory = (
        REPORTS if ROOT == Path("artifacts/regional_release_v2") else ROOT / "reports"
    )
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
        from powercast.v2.reporting import refresh_reports

        refresh_reports(ROOT, report_directory, runtime=args.runtime)

    def run(stage, command):
        status(stage, "running")
        stopped = threading.Event()

        def refresh():
            from powercast.v2.reporting import refresh_reports

            while not stopped.wait(15):
                refresh_reports(ROOT, report_directory, runtime=args.runtime)

        thread = threading.Thread(target=refresh, daemon=True)
        thread.start()
        try:
            with (logs / f"{stage}.log").open("a") as log:
                log.write(
                    json.dumps({"at": stamp(), "stage": stage, "event": "attempt_started"}) + "\n"
                )
                log.flush()
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
                log.write(
                    json.dumps(
                        {
                            "at": stamp(),
                            "stage": stage,
                            "event": "attempt_finished",
                            "returncode": result.returncode,
                        }
                    )
                    + "\n"
                )
        finally:
            stopped.set()
            thread.join(timeout=30)
        if result.returncode:
            status(stage, "failed", f"Exit {result.returncode}; inspect {logs / (stage + '.log')}")
            raise RuntimeError(f"Stage failed: {stage}")
        status(stage, "complete")

    python = sys.executable
    cli = [python, "-W", "ignore", "-u", "-m", "powercast.v2.cli", "--runtime", str(args.runtime)]
    if args.resume_release:
        from powercast.v2.protocol import require_freeze

        require_freeze(ROOT)
        if args.wait_for_final_pid:
            status(
                "existing_final_evaluation",
                "waiting",
                f"Tracking PID {args.wait_for_final_pid}; no duplicate trainer",
            )
            while True:
                from powercast.v2.recovery import study_status
                from powercast.v2.reporting import refresh_reports

                observed = study_status(ROOT)
                if observed.get("pid") != args.wait_for_final_pid or not observed["lock_held"]:
                    break
                refresh_reports(ROOT, report_directory, runtime=args.runtime)
                time.sleep(15)
            status(
                "existing_final_evaluation",
                "complete",
                "Previous trainer released its lock; verify or resume the same evaluation",
            )
    elif args.wait_for_current_studies:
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
            command = [*cli, stage]
            if stage == "lightgbm" and args.recover_interrupted:
                command.append("--recover-interrupted")
            run(stage, command)
    if not args.resume_release:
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
            "tests/models/test_development_workflow_v2.py",
            "tests/models/test_amendment_v2.py",
            "tests/models/test_operational_transition_v2.py",
            "-q",
        ],
    )
    if not args.resume_release:
        run("compare", [*cli, "compare"])
    if args.through == "development":
        status(
            "development_review",
            "ready_for_review",
            "Comparison report saved. Protected 2024 evaluation, freeze and activation not run.",
        )
        return
    run("protected_source_metadata", [python, "-m", "powercast.v2.preflight"])
    run("freeze", [*cli, "freeze"])
    run("final", [*cli, "final"])
    run(
        "final_model_card",
        [python, "-c", "from powercast.v2.report import model_card; model_card()"],
    )
    if args.through == "evaluation":
        status(
            "final_review",
            "ready_for_review",
            "Frozen 2024 evaluation and model card saved. No operational activation.",
        )
        return
    run("refresh_live_inputs", [*cli, "bootstrap"])
    run("backfill_operational_history", [*cli, "backfill"])
    run("refit", [*cli, "refit"])
    # This is the explicitly requested initial shadow activation, never automatic promotion
    # of a later model or authorization for demand-control decisions.
    selected = json.loads((args.runtime / "last_packaged_release.json").read_text())
    run("activate_initial_shadow", [*cli, "activate", selected["release_id"]])
    run("backup", [*cli, "backup", str(args.runtime / "backups" / (pd_stamp() + ".sqlite3"))])
    status(
        "prospective_pilot",
        "ready_to_start",
        "Verified release activated. Worker startup has not yet been verified; "
        "seven actual days are required.",
    )
    if args.start_pilot:
        run("shadow_worker", [*cli, "worker"])
        status(
            "prospective_pilot",
            "stopped",
            "Worker exited. Use stored availability evidence to assess elapsed pilot days.",
        )


def pd_stamp():
    return stamp().replace(":", "").replace("+", "_")


if __name__ == "__main__":
    main()
