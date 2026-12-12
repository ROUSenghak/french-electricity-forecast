# Application guide

Powercast forecasts hourly electricity demand (MW) for the 12 regions of mainland France, for
each of the next 24 hours. It is a Streamlit dashboard on top of a FastAPI service, plus an
optional hourly worker that issues the live forecasts.

## Start it

From the repository root (Python 3.12 and [`uv`](https://docs.astral.sh/uv/)):

```sh
uv sync --locked --extra platform
uv run python scripts/run_control_tower.py               # demonstration mode
uv run python scripts/run_control_tower.py --live-worker # also issue live forecasts
```

Open <http://127.0.0.1:8501>. API documentation is at <http://127.0.0.1:8000/docs>.
Ctrl+C stops everything the launcher started. If ports 8000 or 8501 are taken, the launcher
says so and exits.

**Demonstration mode** (no worker) still shows:

- the most recent forecast stored on this machine, clearly marked as not current;
- the retrospective Sep–Dec 2026 forecasts and the model comparison.

On a fresh checkout without the local runtime, the Historical analysis page uses the bundled
sample in `data/sample/` (1- and 24-hour-ahead forecasts) and Model comparison uses the committed
evidence record `docs/chronos2_evidence.json`. The Forecast page then explains that no forecasts
are stored yet. No numbers are invented in either mode.

## Pages

| Page | Question | Data |
| --- | --- | --- |
| Forecast | What demand is expected in my region over the next 24 hours? | Live forecasts saved by the worker |
| Historical analysis | How close were past forecasts to actual demand? | Retrospective Sep–Dec 2026 run of the deployed model (and Chronos-2) |
| Model comparison | Which method is most accurate? | Protected 2024 test and the Sep–Dec 2026 benchmark |
| About | What data, method and limitations? | Text |
| Technical › System status | Is the worker running and is the data fresh? | Worker heartbeat, data age, job log |

All times are French local time (Europe/Paris). The API and storage use UTC.

### Three kinds of forecast

- **Live**: issued by the worker at the top of each hour, using demand published at least two
  hours earlier. Stored once and never changed. The Forecast page shows the current hour's
  forecast when it exists; otherwise it shows the latest one and says why.
- **Earlier live forecasts**: pick an older issue time on the Forecast page. Actual demand
  appears once the worker has collected it.
- **Retrospective**: the deployed model (and Chronos-2) run after the fact on every hour from
  11 Sep to 10 Dec 2026, under the same two-hour data rule. Labelled as such wherever shown.

### Uncertainty range

The 90 % range comes from the model's own errors over the previous 90 days, with at least 200
errors per region and horizon. After a long worker outage there are too few recent errors, so
forecasts are issued without a range and the page says so. The range returns after about nine
days of continuous operation. In the autumn 2026 retrospective test the range held 84 % of the
time, not 90 %.

## Running the worker

The worker needs the verified active release in the runtime folder
(`~/Library/Application Support/Powercast/runtime` on macOS, `~/.local/share/powercast/runtime`
on Linux, or `POWERCAST_LIVE_RUNTIME`). It can run on its own:

```sh
uv run python -m powercast.v2.cli worker
```

At minute 50 of each hour it downloads the last nine days of RTE real-time data. At the top of
the next hour it issues forecasts for all 12 regions. After an outage the first forecast
therefore appears at the first full hour after a minute-50 download. Hours when it was not
running are logged as `missed` and never backdated. Only one worker runs at a time
(`worker.lock`). Keep the computer awake for continuous operation.

A daily `revision_fetch_failed: Demand source returned no records` entry is expected: RTE
publishes consolidated regional data with a delay of a few months, so the last 60 days have none.

Back up the live database with SQLite's backup, never by copying a live file:

```sh
uv run python -m powercast.v2.cli backup /absolute/path/new-backup.sqlite3
```

## Docker

`docker compose up` starts the API and dashboard with the bundled sample (demonstration mode).
The `live` profile adds a worker, but a fresh volume has no release package. Provision one as
described in [the regional runbook](regional_release_v2.md) first. Docker has not been re-tested
since the December 2026 interface change.

## Python environment on macOS

Use a native arm64 `uv` (`/opt/homebrew/bin/uv`). An Intel `uv` runs Python under Rosetta and
installs x86_64 wheels that LightGBM cannot load. The repository's `.venv` is a symlink to
`~/.venvs/powercast`: inside an iCloud-synced folder such as Desktop, iCloud marks `.pth` files
hidden and Python then cannot import `powercast`. To recreate the environment:

```sh
uv venv --python 3.12 ~/.venvs/powercast
ln -sfn ~/.venvs/powercast .venv
uv sync --locked --extra platform --extra training
```

Earlier dashboard versions are described in [the archive](archive/README.md).
