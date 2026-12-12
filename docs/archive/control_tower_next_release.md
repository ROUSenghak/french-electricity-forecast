# Next release plan: reliable operation before live forecasting

This is the historical baseline roadmap. Current product consolidation follows the
[consolidation plan](control_tower_consolidation_plan.md) and [current guide](control_tower_2026_09.md). The regional v2 transition is now governed by the
[source-quality amendment and runbook](source_quality_amendment.md); see
[current execution evidence](../reports/regional_release_v2/index.html) for completed work and
remaining final-evaluation/pilot stages. Dated verification results below are not live status.


Status: Stage 1 items 1–3 are implemented: transactional run/audit persistence, controlled
storage failures, and a rolled-back readiness write probe. The remaining stages are planned.
No model is promoted by this work.

Frontend addition: the [regional experiment explorer](regional_explorer.md) now links
the existing 12-region benchmark to a map, forecast series, hour slider and error grid.
It is a historical evidence workspace, not a multi-region serving release; the operational
stages below still apply.

## Starting point

The current application serves a saved regional Ridge model through FastAPI, preserves
historical forecasts in SQLite, and displays them in Streamlit/Plotly. It uses a fixed,
checksummed Île-de-France snapshot with 8,568 eligible hourly origins in 2023. Training and
feature construction retain the original research design. The original national ingestion
pipeline remains separate; regional model comparisons are development experiments.

The model bundle, replay snapshot and reports are generated artifacts, not source code.
The platform files are still uncommitted working-tree changes on top of `d31b7ff` at review
time. Preserve them. See [the baseline guide](control_tower_2026_09.md) for current launch commands.

The next release should answer: **Can I start the application predictably, trust its run
status, and recover from a failure without losing or duplicating forecasts?**

## Evidence that determines the first priority

An isolated fault injection used the existing synthetic model fixture and a temporary
database. It made `RunStore.attempt()` raise `sqlite3.OperationalError` after prediction.
The API returned **500**, even though **one forecast was saved**. Readiness remained **200**.
No user database or original model was changed by the probe.

At that review, `RunStore.save()` committed the forecast separately, then the endpoint wrote
the success audit outside its exception handler. Readiness checked database reads only.
The implemented fix commits the run and success audit together, handles error-audit failures,
and checks readiness with a write that is rolled back. Regression tests now cover the fault,
read-only and locked storage, commit failure, concurrent retries, and recovery.

The review also encountered iCloud-offloaded sources, Git metadata, bytecode and test caches.
The running API's liveness endpoint responded while readiness initially timed out; readiness
responded after local file restoration. Runtime storage needs a dependable local location.
Do not treat a cloud-synced directory as a deployment volume.

## Stage 1 — reliable saved runs and a reproducible local release

**Build:** a consistent storage-failure contract, failure tests, and a verified launch path.

1. Make a newly persisted forecast and its success audit one transaction. A failed commit
   must return a structured 503 and leave no partial successful run. A repeated request
   must still return the original saved forecast and creation time.
2. Handle failures when recording rejected or failed attempts without masking the intended
   422/503 response with an uncaught 500. Keep a fallback in the process log.
3. Define readiness to include required storage capability. Test a database that can be
   read but cannot be written, and document how quickly readiness detects the fault.
4. Document a nonsynced runtime directory through `POWERCAST_RUN_DB`; test backup and restore
   using SQLite's backup API and a separate restore database. Preserve existing records.
5. Test startup, occupied ports, child-process failure, Ctrl+C, and SIGTERM cleanup.
6. Make maintained-code CI pass without hiding real findings. Separate generated/untracked
   files from maintained source when assessing current lint failures. Avoid changing
   fingerprinted experimental code simply to reformat it.
7. Run the existing Compose deployment when Docker is available. It must start healthy,
   reproduce the reference forecast, and retain runs across `down` and `up` without deleting
   the named volume. A YAML parse is not a container test.

**Relevant files:** `src/powercast/api/app.py`, `tests/api/test_control_tower.py`,
`scripts/run_control_tower.py`, `.github/workflows/ci.yml`, `Dockerfile`, `compose.yaml`.

**Exit checks:** injected audit failure is controlled and atomic; repeated requests do not
duplicate a run; restored database reproduces a saved payload; launcher cleans up children;
all maintained-code checks pass. Record Docker as pending until it is actually exercised.

**Learn:** a transaction groups writes so they succeed together or roll back together.
Liveness asks whether the process responds; readiness asks whether it can do its required job.

## Stage 2 — automated historical operation and delayed evaluation

**Build:** a small scheduled replay worker plus separate forecast and evaluation records.

Use the existing origin catalogue and inference code. Add a command accepting a bounded
start/end origin range, with a durable progress record, capped retries, and resume behavior.
Keep replay time distinct from the computer's current clock. Start with an hourly schedule;
do not introduce a distributed task platform before this single-worker version is measured.

Separate immutable forecast records from observations and evaluations before introducing
live actuals. Today the saved JSON includes future actuals and the whole snapshot digest.
In the next design, later observations must update evaluation evidence without rewriting
the issued forecast or inventing another forecast identity.

Suggested records:

| Record | Core fields |
| --- | --- |
| Forecast run | Region, origin, model/input/service identity, creation time, 24 predictions |
| Observation vintage | Region, target hour, value, quality, retrieval/publication times when supplied |
| Evaluation | Run ID, observation-vintage identity, evaluation time, coverage and scores |
| Job attempt | Requested origin, start/end time, status, retry count, failure reason |

**Exit checks:** run a fixed 48-origin fixture; interrupt after several commits; resume and
obtain exactly one forecast per requested identity. Duplicate worker requests must converge
to the same saved run. Reveal actuals incrementally: scores must use only available matching
hours, show their coverage, and leave forecast hashes unchanged. Check UTC elapsed hours
across both DST transitions and preserve unavailable-origin failures.

**Learn:** idempotency means retrying an operation does not create an extra logical result.
Evaluation happens later than issuance; it should have its own version and timestamp.

## Stage 3 — live-input readiness and shadow operation

**Build:** a separate operational input contract and model release suitable for current origins.

First verify the current official regional demand source, permissions, publication cadence,
revision behavior, and available history. Reuse national ingestion patterns where applicable,
but do not assume the national adapter already supplies regional live consumption.
Store received source vintages with retrieval times and quality. Extend verified calendar
coverage and measure whether the required historical inputs arrive before issuance.

The current replay bundle explicitly rejects protected 2024-and-later targets. A live release
needs a separately versioned training/release policy and compatible bundle. Do not remove
that replay guard and relabel the old bundle as live. Preserve the protected 2024 final
evaluation and the isolated 2026 case study's methodological boundaries.

Begin shadow operation: issue and save forecasts automatically for evaluation, with no
operational demand alert. Proposed engineering observation period: seven consecutive days;
this is a pipeline check, not enough evidence of seasonal forecasting skill. Record missing
inputs, source age, forecast availability and failures as well as MAE/RMSE/WAPE/bias.

**Exit checks:** delayed, missing, duplicated, revised, and out-of-order source messages do
not leak future information or overwrite raw snapshots; stale inputs produce a visible
failure; actuals reconcile to the same hourly target definition. Collect at least 168 valid
historical hours before the first usable origin. Document every availability assumption.

**Learn:** observation time, publication time, retrieval time and forecast issue time serve
different purposes. A later definitive value is not proof of what was known at issuance.

## Stage 4 — evidence across runs, regions, and model candidates

**Build:** a performance view that distinguishes a single forecast from aggregate evidence.

Add error by horizon and week, signed bias, coverage, and paired model differences. Query
evaluations with explicit region, period, origin and observation-vintage rules. Overlapping
origins forecast the same target repeatedly: count them as forecast instances, not unique
consumption hours. Summed consumption across overlapping forecasts is not realized energy.

Then add a second region through a model registry and region-specific input snapshots.
Generalize the dashboard labels and routing while retaining the existing model interfaces.
Expand to the remaining regions only after routing and isolation checks pass.

Keep regional Ridge as the serving baseline initially. Evaluate the existing weather Ridge
challenger on matched cohorts. Archived delayed weather and issued future-weather forecasts
are different inputs and require separate experiments. Reuse the completed SARIMA/Ridge
evidence, including transition errors, when explaining candidate tradeoffs.

**Exit checks:** aggregate errors reconcile to their underlying saved forecast/actual pairs;
comparisons share eligible rows and expose missing forecasts; one region cannot invoke
another region's bundle; a challenger is never promoted automatically because of one chart.
Document any model-selection threshold before reviewing new evaluation results.

**Learn:** lower average error can coexist with worse behavior at a particular horizon or
region. Selection needs paired evidence and operational checks, not just a ranked metric.

## Stage 5 — a shared deployment

Choose a hosting environment after measuring the local workload. Add access control,
secret configuration, backups with restore drills, HTTPS, and deployment rollback. Keep
SQLite for the measured single-host scope; migrate the run store to PostgreSQL when shared
writers or multiple hosts require it, reusing the project's existing database conventions.
Do not publish a service as part of this planning task.

**Exit checks:** unauthorized access is denied; a bad release rolls back to the prior model
and application; persisted forecasts survive restart and restore; uptime and forecast
availability are measured separately. Set latency and recovery targets from a documented
workload, then test them. Do not invent an unmeasured production SLA.

## Test ladder and immediate next work

| Layer | Current evidence | Next required evidence |
| --- | --- | --- |
| Features and models | Leakage guards and saved-model reproduction tests | Preserve reference predictions after storage changes |
| API | Request validation, metrics, persistence, corrupted snapshot, inference failure | Audit failure, write failure, contention and response consistency |
| UI | Real replay render paths, actuals toggle, origin selection, offline API | Delayed evaluation, stale/failed job status, saved-run recovery |
| Worker | Not implemented | Retry, deduplication, resume, UTC/DST behavior |
| Runtime | Local service checks; Compose files exist | Container startup, shutdown, volume persistence and restore |
| Live sources | Not connected to this application | Publication/retrieval ordering, revisions and freshness |

**The first implementation change is complete: Stage 1's atomic run/audit persistence,
storage-failure responses, readiness check, and regression tests.** The next bounded change
is Stage 1 item 4: a documented nonsynced runtime location and a tested backup/restore flow.
Launcher lifecycle tests, CI cleanup, and actual Docker verification remain release tasks.

The current review's command outputs and fault-injection record are saved under
`reports/control_tower/next_release_review/`. Ordinary tests and fault probes must be reported
separately: an existing passing suite does not imply that every new failure scenario passes.

**Exercise:** imagine the API says “failed” but the forecast already exists in the database.
Explain what should happen when the worker retries, and why one transaction helps make
the response agree with the stored state.
