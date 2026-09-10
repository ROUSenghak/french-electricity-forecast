# Recover development and select a forecasting candidate

Development is complete and its selection is frozen. Current final-evaluation and pilot status
is in the [release evidence index](../reports/regional_release_v2/index.html).
Recovery events and test counts below are dated historical evidence.


The next milestone is a complete development comparison, before a frozen 2024 evaluation.
The runner now stops at that milestone by default. The declared feature contract, candidates,
40-trial budget, selection metric and final gates have not changed.

Verified on 8 September 2026: **45 focused tests passed**; the broader available suite passed
**151 tests with 8 archive-dependent tests excluded**. The unrestricted suite was interrupted
on a national archive metadata read, and a second attempt stalled on a legacy combined-forecast
file. Those runs are not reported as passes. The [verification record](../reports/regional_release_v2/verification/development_workflow/checks.json)
names all exclusions and preserves logs, package checks and desktop/mobile browser results.
Ten recovery/report tests also passed after the final protocol-consistency check was added.

The resumed job preserved all 25 completed LightGBM trial scores, backed up the database,
retained interrupted trial 25 and retried its parameters as trial 26. Consult `study-status`
for current progress; this paragraph records the recovery event, not a live completion claim.

## Current evidence and outputs

The [interactive comparison report](../reports/regional_release_v2/development_comparison/report.html)
is a dated snapshot. It compares saved predictions against the canonical feature rows, recalculates
scores and reports absent candidates or failed forecasts. Until screening and all three LightGBM
finalists finish, it labels the best available model as a leader, not a selected release.

The adjacent `comparison.json` contains source checksums, cohort definitions, bootstrap intervals,
coverage, candidate failures and the provisional choice when development is complete. The CSV
files retain partition counts, error sums, region/year primary groups, region/horizon errors,
seasonal and weekly diagnostics, calibration statistics and calendar-selected forecast examples.
These are development artifacts, not protected-test scores or issued live forecasts.

The existing research API and dashboard now expose the comparison before a method freeze.
Training status checks the process lock in addition to saved Optuna rows. A stale `RUNNING`
trial is displayed as interrupted; a held lock shows ownership, not proof of useful CPU progress.
The heartbeat and current year/horizon make long fits inspectable.

## Recover an interrupted study

Use the native project Python with platform and training dependencies. On this Mac it is:

```bash
"$HOME/Library/Application Support/Powercast/venv/bin/python" -m powercast.v2.cli study-status
```

Stop or identify any legacy trainer before recovery: older code did not acquire the new lock.
New trainers sharing the output directory cannot run concurrently. Do not delete a held lock file.
To recover and continue development from the repository root:

```bash
python -u scripts/run_regional_release_v2.py --recover-interrupted --through development
```

For only the LightGBM stage:

```bash
python -u -m powercast.v2.cli lightgbm --recover-interrupted
```

Recovery first uses SQLite's backup API and validates the backup. It writes a recovery intent
record, retains interrupted trials as failed attempts and queues their recorded parameters for
retry. Completed trial results remain unchanged. The budget counts completed trials, so failed
attempts do not substitute for the required 40 successful evaluations.

New screening fits checkpoint each completed year/horizon under `screening/`, separate from
the full-horizon `predictions/` catalogue. Retries with the same parameters reuse checkpoints only
after checking their specification and canonical cohort. An interrupted individual fit starts
again; partial fitted trees are not recovered.

Sampler state is now saved with a checksum and Optuna version. The original study did not save
its random-generator state. Its first resumed search therefore records that the continuation is
not guaranteed identical to an uninterrupted search. Existing trials, the declared seed, search
bounds and budget are preserved; subsequent sampler states are checkpointed. A checksum/version
mismatch fails visibly rather than silently using another state.

`study_status.json` records ownership and a 15-second heartbeat. `pipeline_status.json` records
stage transitions; detailed stage logs live in the nonsynced runtime's `pipeline_logs` directory.
Closing the laptop or stopping a process can still interrupt work. On macOS, an optional
`caffeinate -i -w PID` prevents idle sleep while a known pipeline process is alive; it does not
guarantee operation with the lid closed or after shutdown.

## Development checkpoint and later release

The runner completes preparation/tuning, existing baseline and weather studies, full-horizon
predictions, diagnostics, focused tests and the comparison report. It then records
`development_review / ready_for_review` and exits. It does not create a freeze, open 2024,
refit an operational package or activate a release in the default mode.

The report can also be refreshed independently while the study is incomplete:

```bash
python -m powercast.v2.cli compare
```

The three finalists require 216 full-horizon fits: 3 specifications × 24 horizons × 3 years.
These predictions use existing resumable partition files. The report requires complete expected
artifacts before naming a provisional choice and excludes candidates with missing eligible
forecasts. A selected specification still needs the frozen final evaluation.

After development review, the existing end-to-end release path is explicit:

```bash
python -u scripts/run_regional_release_v2.py --through release
```

That command includes protected testing and initial shadow activation. It must not be used as a
generic report refresh. Final gate failure stays experimental; it never authorizes retuning on
2024. Seven elapsed days of live operation remain a separate evidence requirement.

## How to read the comparison

The main leaderboard averages WAPE equally across all region/year groups. Screening scores use
four horizons and appear separately. Horizon, season and weekly plots explicitly label their
aggregate/demand-weighted measures; those are not replacements for the primary metric.

The paired bootstrap resamples seven-day blocks with regions and horizons together. Its report
implementation aggregates absolute-error and absolute-actual sums within each block/region/year;
an independent test reconciles its confidence interval with the existing raw-row implementation.
Development intervals remain exploratory after parameter tuning.

Forecast examples use the first configured region, at 00:00 UTC on 10 January, April, July and
October of the last validation year. These dates are chosen by calendar rather than model error.
Regional heatmaps and aggregate diagnostics carry the broader evidence.

Calibration diagnostics are computed for the current available leader across chronologically
concatenated development years. They use the existing 90-day, 200-residual procedure without an
invented pre-2021 seed. Interval count and eligible count distinguish unavailable intervals from
missed interval coverage. No development interval plot is presented as a passed final gate.

## Verification and learning

Run the focused tests and maintained-code lint checks:

```bash
python -m pytest tests/models/test_release_v2.py tests/models/test_release_execution_v2.py tests/models/test_live_v2.py tests/models/test_development_workflow_v2.py -q
python -m ruff check src/powercast/v2 src/powercast/api/live.py src/powercast/dashboard/live.py scripts/run_regional_release_v2.py tests/models/test_development_workflow_v2.py
```

**Recovery:** what changed is persistence and observable ownership. Why: a database trial state
alone cannot establish that training is alive. Verification exercises locking, stale status,
backup contents, exact parameter retries, budget preservation and sampler checkpoints.
Exercise: explain why marking an abandoned trial failed must not erase its completed neighbours.

**Comparison:** what changed is development evidence independent of freeze. Why: model choice
needs matched cohorts and visible failures before protected testing. Tests reconcile metrics and
bootstrap calculations, reject changed eligibility, and prohibit calls to protected/freeze paths.
Exercise: remove a candidate prediction while leaving its actual present; explain why its score
must become unavailable instead of improving through a smaller denominator.

**Pipeline checkpoint:** what changed is the default stopping point. Why: completed development,
final evaluation and operational deployment are different achievements. A runner test proves the
default cannot invoke freeze, final testing, refit or activation. Exercise: identify which artifact
would demonstrate a real final decision and which would demonstrate seven days of availability.
