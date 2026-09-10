# Powercast control tower

Powercast forecasts mean hourly electricity demand in MW for 12 French regions, at horizons
+1 through +24. The local shadow worker uses the active **LightGBM** release. It records
predictions for observation and evaluation; it does not control the electricity system.

Open <http://127.0.0.1:8501> when the interface is running. The separate
[current status report](../reports/regional_release_v2/index.html) shows pipeline evidence.
The [model guide](control_tower_model_guide.md) explains model identities and scores.
The [verification record](control_tower_consolidation_verification.md) lists implemented changes,
executed checks and environmental limits.

## Workspaces

| Page | Question it answers | Data used |
| --- | --- | --- |
| Live forecasts | What is the current forecast? | Saved worker forecasts and observation vintages |
| Historical replay | How did the selected method forecast 2024? | Frozen final predictions; optional matched Ridge overlay |
| Model performance | How accurate is it, and why was it selected? | Separate final, development and prospective live evidence |
| System health | Is it running and where is attention needed? | Worker heartbeat, source age, job attempts and pilot denominators |
| Research and archive | What did earlier experiments demonstrate? | Original Ridge replay and historical regional experiments |

Live forecasts is the default. Direct links use `?page=live`, `replay`, `performance`, `health`
or `archive`. In live mode, following latest means the **current scheduled origin**, not the most
recent success. Missing regions remain visibly missing. Turn off “Follow latest scheduled origin”
and choose a saved day/hour to revisit an earlier forecast. Refresh does not rewrite it.

The origin is when the forecast was issued; the target is the hour it predicts. UTC remains the
storage/query timezone. The display can use Europe/Paris. Observe the UTC offset around daylight
saving transitions. Actuals can be shown as first available or latest available revisions; the
refresh timestamp defines what was known to the display. Future or immature actuals remain absent.

Historical replay does not run today's operational model against old dates. It reads stored
out-of-sample predictions. Year-boundary curves can be partial because the final evaluation is
bounded by **target year 2024**, not a fixed list of origin dates. The annual evidence stays intact.

## Start the interface

From the repository root, use Python 3.12 with the locked platform dependencies:

```sh
uv sync --locked --extra platform --extra training
uv run python scripts/run_control_tower.py
```

On the configured Mac, the existing native environment is:

```sh
'/Users/macbookair/Library/Application Support/Powercast/venv/bin/python' scripts/run_control_tower.py
```

The launcher starts the API on port 8000 and dashboard on 8501; it rejects occupied ports.
It waits for `/health/application`. Optional Ridge replay artifacts are not required for the
interface to start. `/health/ready` remains the legacy replay readiness check for compatibility.
`/capabilities` lists installed workspaces/assets; `/live/catalog` verifies the active package;
`/live/health` reports worker and data health. These endpoints answer different questions.

For a new worker installation, first provision and verify the intended release and live inputs
using [the regional runbook](regional_release_v2.md). To run a prepared worker:

```sh
uv run python -m powercast.v2.cli worker
```

Starting the interface does not create another worker. `--live-worker` optionally starts one if
its runtime lock is free; otherwise the existing worker is retained. Do not start a second
training pipeline just to open the dashboard.

## Reports independent of training

```sh
uv run python scripts/refresh_control_tower_reports.py --once
uv run python scripts/refresh_control_tower_reports.py
```

The second command refreshes every 30 seconds with a single-reporter lock. Use one reporting
owner: retire the training runner's report-refresh loop after release handoff; keep its worker
running. JSON/HTML writes are atomic and serialized. A stopped reporter leaves a timestamp and
stale-age warning, not an implication that the displayed data is current.

`POWERCAST_DASHBOARD_URL` controls the report's dashboard link. Its local default is
`http://127.0.0.1:8501`; set an address appropriate to the reader when hosting elsewhere.
The report is technical evidence, while the dashboard is the interactive user interface.

## Stop, restart and recovery

- Ctrl+C or SIGTERM to the interface launcher stops its own API/UI children. A pre-existing
  independent worker continues. If the launcher started a worker itself, it owns that child too.
- Ctrl+C or SIGTERM to the worker requests shutdown. On restart, existing storage and the
  single-worker lock prevent duplicate forecasts. Missed origins must be recorded, never
  reconstructed using newly retrieved inputs.
- Restart the report watcher independently. Refreshing reports does not require model training.
- A suspended training process can resume from memory only while the original process survives.
  After reboot, resume from verified checkpoints instead. A changed data snapshot or fit cutoff
  can invalidate old checkpoint reuse; never force incompatible artifacts together.
- Keep the Mac online and awake for continuous local forecasting. Sleeping or unavailable source
  hours count against operational availability. There is no installed boot-time service manager;
  after reboot start the documented processes and check their health.

Before changing runtime storage, use SQLite backup rather than copying a live WAL database:

```sh
uv run python -m powercast.v2.cli backup /absolute/path/new-backup.sqlite3
uv run python -m powercast.v2.cli restore /absolute/path/new-backup.sqlite3 /absolute/path/new-restored.sqlite3
```

Both destinations must be new. Restore into an isolated location first. Stop services before a
planned switch of the configured runtime. Verify saved payloads and integrity before restarting.
The active-release registry supports rollback only when a verified previous release exists:

```sh
uv run python -m powercast.v2.cli rollback
```

Do not interpret failure of a historical attempt as current failure. Compare its timestamp with
later successful attempts and the current heartbeat. Demand fetch, revision refresh and optional
weather collection have separate effects. A healthy HTTP server does not prove fresh inputs or
successful hourly forecasts.

## Storage, architecture and portability

```mermaid
flowchart LR
    D[Timestamped source snapshots] --> W[Hourly worker]
    M[Verified active LightGBM package] --> W
    W --> F[Immutable saved forecasts]
    D --> O[Observation vintages]
    F --> E[Delayed evaluations]
    O --> E
    F --> A[Read-only live exploration API]
    E --> A
    H[Frozen 2024 evidence] --> R[Read-only historical replay API]
    A --> U[Streamlit control tower]
    R --> U
    S[Worker state and job attempts] --> P[Health and status reports]
```

Runtime defaults to `~/Library/Application Support/Powercast/runtime` on macOS and
`~/.local/share/powercast/runtime` on Linux; override with `POWERCAST_LIVE_RUNTIME`.
Keep operational storage outside synced source folders. `POWERCAST_GEOGRAPHY` optionally points
to the existing checked regional map; otherwise the legacy experiment map path is reused. If the
map is missing, regional tables and curves remain available.

Compose still requires deployment provisioning. A fresh named volume does not contain the Mac's
active release or database. Before enabling the live profile, provision a verified package and a
validated database backup into `/app/runtime/live`, ensure the container user can write runtime
storage, and verify dependencies/code identities in that environment. Mount final evidence and
geography read-only. Never run native and container workers against the same live database at once.
Use `docker compose config`, a real build, startup/health checks, reference parity, and persistence
checks before calling a container deployment verified. Docker execution is not implied by YAML
validation; see the consolidation verification record for what actually ran.

## Evidence and learning

The frozen 2024 mean regional WAPE is 3.6561%, compared with regional Ridge 4.8698%; its nominal
90% intervals achieved 88.50% coverage. These scores belong to the frozen historical evaluation.
Live performance is measured separately. Seven days of job evidence establishes pipeline behavior,
not seasonal reliability. See [the final report](../reports/regional_release_v2/final_evaluation.html)
and [the source amendment](source_quality_amendment.md) for scope and limitations.

Exercise: select one saved live origin, note its release ID, then change the actual-vintage policy.
Explain why the score can change while the forecast and its originally issued interval stay fixed.
For older startup and original Ridge details, use [the archived baseline guide](archive/control_tower_baseline.md).
