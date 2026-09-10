> Historical baseline guide. See [the current control tower](../control_tower.md).

# Electricity consumption control tower — baseline

The linked [regional experiment explorer](../regional_explorer.md) adds a France map,
forecast/observation series, target-hour slider and error grid for the existing 12-region
benchmark. It is a historical evidence workspace; the serving pipeline below continues
to generate and save Île-de-France forecasts.

This is a local, working historical replay platform for Île-de-France. It connects the
existing regional Ridge bundle to a FastAPI service, a persistent run store, and a Streamlit
dashboard. It does not retrain the model during a request. It does not forecast live demand.

See [the next-release plan](../control_tower_next_release.md) for staged improvements,
acceptance tests, and the storage-failure case identified during the follow-up review.

## Start here

From the repository root:

```bash
uv sync --locked --extra platform
uv run --extra platform python scripts/run_control_tower.py
```

Open <http://127.0.0.1:8501>. API documentation is at <http://127.0.0.1:8000/docs>.
Ctrl+C in the launcher terminal stops both services. The launcher refuses occupied ports.
On the current Mac the verified native environment can also run:

```bash
/private/tmp/powercast-classical-native/bin/python scripts/run_control_tower.py
```

The local bundle and replay snapshot were prepared during implementation. Generated files
are ignored by Git; a fresh checkout needs the same verified data artifacts. If the bundle
is absent, follow [the Ridge replay guide](../regional_ridge_replay.md) to reproduce it.
With that bundle and the original development inputs available, prepare the compact snapshot:

```bash
uv run --extra platform python -m powercast.serving.replay_data
```

Preparation reuses the existing regional loader, verifies source checksums against the
bundle, and retains demand and calendar columns only. The loader also reads the existing
weather/population dependencies while building the original research frame; neither is
a predictor in this serving baseline. Raw regional 2024 is not opened. Existing snapshot
directories are never overwritten; use `--output` for a new one.

The prepared real snapshot has 8,568 eligible hourly origins from 1 January to 30 December
2023. Origins require 168 consecutive observed historical hours and 24 target-calendar
hours within the validation period. Missing historical demand excludes an origin; missing
future actuals do not prevent prediction and are excluded from scoring with coverage shown.

## What to try

1. Open the default 10 January 2023, 00:00 UTC forecast. Inspect the expected peak.
2. Hide actuals. This shows only the observations available before issuance and the forecast.
3. Reveal actuals. Compare the forecast line with demand, then inspect signed hourly errors.
4. Change the hour and press **Generate forecast**. The displayed title always identifies
   the saved forecast being shown; changing a control alone does not change the run.
5. Open **Saved runs & health**, select the earlier run, and reopen it. Restart the API:
   the run remains available. Download the hourly values from the explorer's expander.

**Exercise:** identify the hour with the largest absolute error. Explain why that error can
be much larger than MAE, and why bias can be close to zero while MAE remains large.

## Architecture and learning map

```mermaid
flowchart LR
    R[Verified development sources] --> P[One-time replay preparation]
    P --> D[Immutable hourly snapshot]
    M[Existing 24 Ridge pipelines] --> A[FastAPI]
    D --> A
    A --> S[SQLite saved runs]
    A --> V[Streamlit and Plotly]
    S --> V
```

| File | Responsibility | Concept to learn |
| --- | --- | --- |
| `serving/replay_data.py` | Build and validate a compact snapshot | Separate preparation from serving |
| `api/app.py` | Validate requests, predict, record runs and serve results | API contracts, readiness, persistence |
| `dashboard/app.py` | Controls, views, API requests and error states | UI state versus saved domain data |
| `dashboard/charts.py` | Charts for one forecast vintage | Consistent chart/metric scope |
| `scripts/run_control_tower.py` | Start and stop local services | Process lifecycle |
| `Dockerfile`, `compose.yaml` | Package two services with a persistent volume | Reproducible environments |

Paths in the table are relative to `src/powercast/` unless otherwise shown.

**Training** learns coefficients and preprocessing. **Inference** applies those saved objects.
**Serving** wraps inference with validation, an API, storage, and operational checks.

The API loads the trusted bundle and checked snapshot at startup. It reuses the original
feature builder, masking all demand at/after the forecast origin before building features.
Actual values are joined only after inference for retrospective scoring. The dashboard
gets its data through the API; it never reads raw archives or model files.

SQLite is a small local run store, separate from the project's existing PostgreSQL raw-data
adapters. Each prediction plus its retrospective observations and scores is stored as one
JSON record. The run and its success audit are committed in the same transaction. If either
write or the commit fails, both writes roll back. Parameterized SQL and per-request connections
support this single-host baseline. PostgreSQL migration and multi-host serving are future work.

For duplicate requests, the existing run wins: its predictions and creation time stay intact,
and a successful retry adds one audit record. A retry whose audit fails returns 503 without
changing the original run. A lost HTTP response can still happen after a successful database
commit; retrying the same request safely retrieves the saved result.

**Transaction exercise:** suppose the forecast insert succeeds but the success-audit insert
fails. Previously the API returned 500 while leaving the new forecast saved. Now it rolls
back the new run and returns a structured 503. Fixing the storage fault and retrying can then
save both records together. This makes the stored state and the response easier to interpret.
See [Python's SQLite transaction context manager](https://docs.python.org/3.12/library/sqlite3.html#how-to-use-the-connection-context-manager).

## Forecast and evaluation contracts

- `origin_ts_utc`: simulated issue time; timezone-aware and on an exact hour.
- `target_ts_utc = origin_ts_utc + horizon_hours`, for elapsed horizons 1–24.
- Latest permitted demand hour: origin minus one hour. That one-hour age is an assumption
  of the historical contract, not a measured real-time publication delay.
- `created_at_utc`: when the historical replay was actually computed today.
- `model_id`: bundle manifest SHA-256. `input_id`: prepared model-feature digest.
- `data_id`: snapshot SHA-256, including the fixed retrospective observation vintage.
- `service_id`: API and serving implementation digest.
- `run_id`: digest of these identities; identical requests reuse the saved run and creation
  time. Changed model/input/snapshot/service identities create separate runs. No update or
  delete endpoint exists. Attempts are recorded separately, including rejected origins.

The API validates a typed response containing exactly 24 finite predictions. Forecast
requests accept region and origin only, never arbitrary model paths or uploaded joblib files.
Bundle checksums detect corruption; bundles must still come from a trusted local source.

For the selected run's observed target hours, with error = forecast minus actual:

| Metric | Definition | Interpretation |
| --- | --- | --- |
| MAE (MW) | Mean absolute error | Typical error magnitude |
| RMSE (MW) | Square root of mean squared error | Greater penalty for large misses |
| Bias (MW) | Mean signed error | Positive means overprediction |
| WAPE (%) | 100 × sum absolute errors / sum absolute actuals | Aggregate relative error |
| Observed coverage | Matched observed hours / 24 | Scope of those accuracy metrics |

No observed targets means null accuracy, not zero error. A zero WAPE denominator gives null.
Scores describe one selected forecast, not performance across the full experiment. Calendar
dates and hours in controls/charts are UTC; the forecast header also shows Europe/Paris time.
No uncertainty band is shown because the bundle does not supply calibrated intervals.

Chart contract: Plotly line chart with 48 historical points and 24 forecast/actual points;
dark solid actuals and teal dashed forecasts; gaps preserved; MW and UTC axes. The error
chart has 24 signed bars around a visible zero line. Each view uses the same saved run.
Hiding actuals also removes them from the displayed table and CSV. Desktop and narrow-screen
layouts are checked in a browser; screenshots live under `reports/control_tower/`.

## API examples and configuration

```bash
curl http://127.0.0.1:8000/health/ready
curl -X POST http://127.0.0.1:8000/forecasts \
  -H 'Content-Type: application/json' \
  -d '{"region_code":"11","origin_ts_utc":"2023-01-10T00:00:00Z"}'
curl http://127.0.0.1:8000/runs
```

Endpoints: `/health/live`, `/health/ready`, `/catalog`, `POST /forecasts`, `/runs`,
`/runs/{run_id}`. Missing bundle/snapshot produces readiness 503. Invalid origins produce
422, even if recording the rejection also fails. Inference or storage failures return 503;
failed audit logging falls back to the process log. Database errors on saved-run reads also
return a structured 503. No fabricated forecast is substituted. Startup failures, including
a corrupt run database, are explained in the API log. Restart after repairing an input artifact.

Readiness performs an attempted success-audit insert and rolls it back on every request.
It leaves no probe records, detects a read-only database or blocked audit writes, and waits
at most one second for SQLite write-lock contention before returning 503. This lock timeout
is not a limit on filesystem stalls or total HTTP time. The next successful check restores
readiness. Liveness remains available while storage is unavailable. The probe does not
guarantee that a later transaction will commit, so every forecast also handles storage errors.

| Environment variable | Default |
| --- | --- |
| `POWERCAST_BUNDLE` | `artifacts/regional_ridge/ile_de_france_2023` |
| `POWERCAST_REPLAY` | `artifacts/control_tower/replay` |
| `POWERCAST_RUN_DB` | `artifacts/control_tower/runs.sqlite3` |
| `POWERCAST_EXPERIMENTS` (optional workspace) | `artifacts/control_tower/experiments` |
| `POWERCAST_API_URL` (dashboard only) | `http://127.0.0.1:8000` |

For separate terminals:

```bash
uv run --extra platform uvicorn powercast.api.app:app --host 127.0.0.1 --port 8000
uv run --extra platform streamlit run src/powercast/dashboard/app.py --server.address 127.0.0.1
```

Once Docker is installed, the supplied alternative is:

```bash
docker compose up --build
docker compose down
```

Compose mounts the prepared model/snapshot read-only and keeps runs in a named volume.
`down` retains runs; deleting the volume would delete them. The container runs as a non-root
user. Ports bind to localhost. Docker is not installed on the current Mac, so container
execution has not been verified here. Local Python service execution has been verified.

## Checks and boundaries

```bash
uv run --extra platform pytest
uv run --extra platform ruff check src/powercast/api/app.py src/powercast/dashboard \
  src/powercast/serving/replay_data.py tests/api tests/dashboard scripts/run_control_tower.py
```

API tests use fitted synthetic pipelines without raw data and check metrics, persistence,
request validation, missing inputs and corruption. Storage regressions additionally cover
audit-insert failure, a failure just before commit, read-only storage, a held writer lock,
failed error logging, concurrent duplicate requests, and recovery after removing a fault.
An optional real-data dashboard test
executes chart/table paths, hiding actuals, selection changes, and forecast generation.
The full existing suite remains part of verification. CI installs the platform extra;
existing unrelated repository-wide Ruff failures are not repaired by this change.

Initial baseline verification: **83 tests passed** (265 dependency deprecation warnings).
New Python code passes Ruff lint and formatting. The existing 344 lint findings and four
formatting failures remain in unrelated files. The browser rendered both charts and the
tables, downloaded a 24-row CSV, and was checked at 1440px and 390px widths with no page
errors. API predictions reproduce the packaged example within 5 × 10⁻¹¹ MW (JSON rounding).

Storage-update verification: **93 tests passed** (362 dependency deprecation warnings),
including ten added storage regression cases. Modified code passes lint and formatting.
After restarting the local services, an existing saved forecast was unchanged, repeated
requests returned identical results, and the reference model predictions still matched.
Evidence lives under `reports/control_tower/atomic_storage_review/`. Stage 1's backup/restore,
launcher lifecycle, CI cleanup, and Docker execution checks remain separate follow-up work.

This baseline is for local production practice. Live ingestion, scheduling, authentication,
TLS, backups, alerts, multiple regions, model promotion, and measured publication vintages
are later milestones. The original research files, model parameters and protected final
evaluation remain unchanged. A successful replay demonstrates the serving workflow; it
does not establish live accuracy or justify a supply-shortage alert.

Implementation references: [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/),
[Streamlit Plotly charts](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart),
and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest).
# Regional live extension

The v2 two-hour regional pipeline and local shadow worker are documented in
[`regional_release_v2.md`](../regional_release_v2.md). `/live` endpoints and the new dashboard
workspaces are separate from the historical replay documented below. The live workspace
reports an unavailable release until packaging and activation complete; seven actual days
of observation and prospective evaluation remain distinct requirements.
