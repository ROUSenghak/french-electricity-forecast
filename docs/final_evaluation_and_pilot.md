# From development selection to a live shadow pilot

The original September 9 source-validation failure is a **preserved historical attempt**.
The linked [source-quality amendment](source_quality_amendment.md) governs the separate amended
2024 evaluation. Its real-time progress, data audit, final results and pilot state appear in the
[current evidence index](../reports/regional_release_v2/index.html). Do not infer current execution
from this runbook or from the original failed attempt.

Development is complete: 40 LightGBM trials, three full-horizon finalists and the baseline
comparisons. Trial 36 was selected under the original 0.01 percentage-point
simplicity tolerance and passed the amended final evaluation. The operational release uses
a separate refit; see the [current control tower guide](control_tower.md). Trial 39 has the lowest development WAPE. The
[development review](../reports/regional_release_v2/development_review.md) explains the choice,
reconciles the scores and records the limits of the evidence.

## Freeze and evaluate

Use the configured Python 3.12 interpreter from the repository root. No protected regional
2024 target should be read before the freeze succeeds.

```bash
python -m powercast.v2.cli amend
python -m powercast.v2.preflight
python -m powercast.v2.cli freeze
python -u scripts/run_regional_release_v2.py --resume-release --through evaluation
```

Freeze recomputes the streaming comparison against the canonical feature cohorts. It records
the chosen method, comparisons, code, dependencies, dependency lock, calendar input and
development prediction/manifest checksums. Altering these inputs blocks protected evaluation.
When source validation succeeds, the evaluation-only command writes the final decision and model card, then stops without
activation. This command can resume the same frozen evaluation; it cannot tune another model.

The selected specification and regional Ridge are fitted using the purged eligible labels
through 2023. Their predictions cover all 2024 targets and all 24 horizons. The historical
context begins at December 23 23:00 UTC to cover the first +24-hour target's full rolling
window. Calibration is seeded from 2023 out-of-sample forecasts and updated chronologically.

Training saves each completed fit in `final_2024_amendment_1/{chosen,reference}/fits/`, with checksums,
input/specification/cutoff binding and a progress file. An interrupted fit must be retrained;
completed verified fits are reused. Both final prediction files have integrity checks. Once
`decision.json` exists, rerunning returns the recorded decision without reopening targets.

Inspect progress with:

```bash
python -m powercast.v2.cli study-status
```

`stage`, `role`, `completed_fits`, `total_fits`, process lock and heartbeat distinguish fitting,
prediction, diagnostics and gate evaluation. `pipeline_status.json` records orchestration.
The native nonsynced runtime's `pipeline_logs/` directory contains stage logs.

## Continue to operational shadow use

```bash
python -u scripts/run_regional_release_v2.py --resume-release --through release --start-pilot
```

This resumes the frozen evaluation if needed, generates its model card, refreshes operational
inputs, constructs a chronological calibration seed, refits the frozen specification, packages
and verifies it, activates the initial shadow release, backs up SQLite, and runs the worker.
It does not repeat development tuning. Without `--start-pilot`, it stops with the worker
marked `ready_to_start`, not `observing`.

The runner checks protected-source quality metadata before invoking freeze/final. This does
not read consumption values. The loader still validates actual raw data after the freeze.
The approved boundary exception is verified against exact raw keys before fitting.

The selected release's final gate status is preserved: `validated_shadow` if all gates pass,
or `experimental_shadow` if any fail. Neither allows operational demand-control decisions.
Failures are evidence, not permission to retune on 2024. Live inference remains subject to
complete inputs, source availability and issuance deadlines; none may be bypassed for launch.

Run the API/dashboard separately with `python scripts/run_control_tower.py` when the worker
already runs. Do not add `--live-worker` to that second launcher. Use the same runtime location.
Keep the host awake and connected. Seven actual consecutive days of worker/forecast evidence
are still required; a process launch or passing unit test does not satisfy that milestone.

## Tests and learning

The [verification directory](../reports/regional_release_v2/verification/final_transition/)
contains test/build logs. Tests exercise the New Year context, fit interruption/resume,
changed inputs and checkpoints, altered final reference predictions, protected access,
calibration availability and evaluation-only orchestration. Container execution is not claimed
on a host without Docker. The broader suite records excluded historical artifact checks.

What changed: resumable final fitting, stronger integrity checks, the corrected initial context,
and explicit evaluation-only/resume/worker-start transitions. Existing development predictions,
feature rules, model settings and metrics remain unchanged.

Why: final evaluation must be reproducible and independent of model selection, while operations
must record actual behaviour rather than infer success from a completed training script.

How verified: synthetic failure and temporal-boundary tests, canonical cohort reconciliation,
recorded real execution, package checks and later prospective worker evidence.

Exercise: stop a synthetic training run after two fits and identify which files permit resuming.
Then explain why changing the cutoff or data should prevent reusing those fits. Finally,
distinguish a failed interval gate from a software crash and from a missing live source hour.
