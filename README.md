# French Electricity Demand Forecasting

Hourly electricity demand (MW) for 12 metropolitan French regions, forecast 1–24 hours ahead from
RTE demand published up to two hours before each forecast. This is a scientific and portfolio
project, not a production system.

## Run the application

Requirements: Python 3.12 and a native [`uv`](https://docs.astral.sh/uv/) (on Apple Silicon,
`brew install uv` with the arm64 Homebrew in `/opt/homebrew`).

```bash
uv sync --locked --extra platform
uv run python scripts/run_control_tower.py               # demonstration mode
uv run python scripts/run_control_tower.py --live-worker # also issue a forecast every hour
```

Open <http://127.0.0.1:8501>. The application has four pages:

- **Forecast**: pick a region and see expected demand for the next 24 hours, with a 90 % range
  once the worker has collected enough recent errors (see the guide).
- **Historical analysis**: compare past forecasts with the demand that actually occurred.
- **Model comparison**: the deployed LightGBM model against Chronos-2 and simpler baselines.
- **About**: data, method and limitations in plain language.

Technical checks (worker heartbeat, data freshness, job log) are under **Technical › System
status**. Without a running worker, the Forecast page shows the most recent stored forecast and
says it is not current. The other pages work from stored or bundled results. See
[the application guide](docs/control_tower.md) for details and troubleshooting.

## Results

Scores are mean regional WAPE (lower is better). The forecasts compared in each window are identical across models.

| Evaluation | LightGBM release | Chronos-2 (zero-shot) | Reference |
| --- | --- | --- | --- |
| Protected 2024 test, tested once after freezing the choice | **3.66 %**, intervals 88.5 % | – | Regional Ridge 4.87 % |
| Sep–Dec 2026, after the release's training cutoff | 4.21 %, intervals 83.9 % | **3.69 %**, intervals 85.8 % | Weekly naive 7.77 % |

Sources: the release decision record, and [the Chronos-2 benchmark](docs/chronos2_benchmark.md)
with its [evidence file](docs/chronos2_evidence.json).

## Conclusion

- A pooled LightGBM with calendar and lagged-demand features beat regional Ridge on the protected
  2024 year. The paired 95 % interval was −1.38 to −1.08 percentage points, and it passed every
  predeclared gate. It remains the project's release.
- With no training on French data, Chronos-2 was more accurate than that release on autumn 2026 in
  all 12 regions, every month and all 24 horizons. The paired 95 % interval was −0.88 to −0.19 pp.
  It stays a research challenger: promoting it would need the same protocol (frozen choice,
  protected period, shadow pilot).

**Limitations.**
- The Chronos-2 comparison covers one season and one context length, scored against provisional
  real-time actuals.
- Neither model reached nominal 90 % interval coverage in autumn 2026, and LightGBM fell below the
  85 % gate.
- No weather inputs are used.
- Live validation is incomplete. The shadow worker ran for 15 hours on 2026-09-10 (192 forecasts)
  and then stopped, so the required seven-day pilot never took place.

## What a fresh checkout contains

- Generated artifacts (`artifacts/`, `reports/`) and raw data are Git-ignored. The release package
  and live database live in the local runtime (`~/Library/Application Support/Powercast/runtime`).
- `data/sample/retrospective_forecasts.parquet` (2.6 MB) holds the 1- and 24-hour-ahead rows of
  the Sep–Dec 2026 benchmark, so Historical analysis and Model comparison work without them.
- The hourly 2024 test predictions are no longer on disk. Only their checksums and scores remain,
  in the release's `decision.json`. The 2024 results are reported from that record.
- Tests: 176 pass. 8 skip because they need generated artifacts (full RTE archive, regional
  benchmark, weather comparison, combined experiment, parameter study, experiment snapshot,
  canonical feature artifacts).

## Documentation

- [Application guide](docs/control_tower.md) and [Chronos-2 benchmark](docs/chronos2_benchmark.md)
- [Regional release runbook](docs/regional_release_v2.md) and [repository map](docs/repository_map.md)
- [Source-quality amendment](docs/source_quality_amendment.md); earlier dashboards in
  [the archive](docs/archive/README.md)

## Background

A reproducible project for forecasting metropolitan French electricity demand over the
next 24 elapsed hours. The methodological contract lives in
[`PROJECT_SPEC.md`](PROJECT_SPEC.md).

The separate **12-region v2 release** uses
[`configs/regional_release_v2.yaml`](configs/regional_release_v2.yaml): demand available through
origin minus two hours, expanding 2021–2023 validation, protected 2024 evaluation, and a local
shadow worker. Its [runbook and teaching notes](docs/regional_release_v2.md) explain the full
pipeline and its current execution status. Existing one-hour experiments and serving replay
remain historical evidence. A running study or passing software tests is not a model release.

[Development recovery and model selection](docs/development_model_selection.md) documents the
resumable LightGBM study and visual comparison report. The pipeline runner stops for development
review by default; `--through release` explicitly includes protected testing and shadow activation.

[Final evaluation and pilot runbook](docs/final_evaluation_and_pilot.md) describes the completed
development review, resumable frozen fits, evaluation-only checkpoint and explicit worker startup.

The [dataset validation guide](docs/datasets/validation_layers.md) organizes the current checks
into schema/structure, data quality, ML-specific checks and pipeline gates. Its
[PDF and build instructions](docs/datasets/README.md) preserve the dated dataset dictionary
and distinguish enforced controls from proposed improvements.

## Setup

Requirements: [`uv`](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --extra platform --extra training
uv run pytest
```

`uv` reads `.python-version`, creates `.venv`, installs the project in editable mode, and
uses the committed `uv.lock` for reproducible resolution.

On Apple Silicon, use a native arm64 `uv` (`/opt/homebrew/bin/uv`). An Intel `uv` runs Python
under Rosetta and installs x86_64 wheels; LightGBM then fails to load. In an iCloud-synced
folder (such as Desktop), iCloud marks `.venv/**/*.pth` hidden and Python cannot import
`powercast`. This checkout's `.venv` is therefore a symlink to `~/.venvs/powercast`, outside
iCloud. The [application guide](docs/control_tower.md) shows how to recreate it.

## RTE ingestion

The first pipeline reads every column from RTE's national consolidated-and-definitive
éCO2mix dataset through the official ODRÉ API. Download one UTC day and validate it with:

```bash
uv run powercast-rte download --start 2024-01-01 --end 2024-01-02
uv run powercast-rte validate data/raw/rte/eco2mix-national-cons-def_20240101_20240102.csv
```

The downloader treats the end date as exclusive, retries transient failures up to three
times, writes through a temporary file, verifies the required source schema, and creates a
checksum metadata sidecar containing the complete downloaded schema. Raw downloads are
immutable and ignored by Git.

Official DST timestamp duplicates and gaps are preserved unchanged in the immutable raw
archive and reported in each sidecar. The canonical builder treats `date_heure` as a candidate
instant and verifies that its `Europe/Paris` representation agrees with the source `date` and
`heure` labels. Nonexistent March 02:xx records are quarantined rather than deduplicated, and
the source's absent October fold remains missing rather than being manufactured or imputed.

To download the complete modelling source period in monthly chunks:

```bash
uv run powercast-rte download --start 2016-01-01 --end 2025-01-01 --monthly
```

Build the canonical realized half-hour series, strict UTC-hour target, DST diagnostics, and
machine-readable quality report with:

```bash
uv run powercast-rte build
```

Generated tables are written to `artifacts/rte/`; quality evidence is written to `reports/`.
The target is the mean realized French demand from the two valid half-hour observations in
each elapsed UTC hour. The full 78,912-hour UTC grid is preserved. Nine October transition
hours have no source observations and remain `load_mw = null`, `observation_count = 0`, and
`target_quality_status = missing`; no target is imputed.

Hourly quality is derived from both contributing half-hours: `definitive`, `consolidated`, or
`mixed`. The 2024-12-31 23:00 UTC target is consolidated. A definitive-only benchmark should
filter `target_quality_status == "definitive"`, not hard-code a date exclusion.

Missing-target policy for v1.0:

- preserve missing rows in the canonical timeline;
- exclude null targets from fitting and from MAE, RMSE, WAPE, and Bias;
- keep missing historical load explicit in future lags and rolling statistics;
- do not interpolate or otherwise impute target/load history.

After configuring `POWERCAST_DATABASE_URL` and installing the PostgreSQL extra, load the
validated hourly table idempotently:

```bash
uv sync --extra postgres
uv run powercast-rte load-postgres
```

## Météo-France ingestion

Historical weather uses [Météo-France's open, climatologically controlled hourly
archive](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires).
Metropolitan timestamps are supplied in UTC. The downloader discovers department-period
resources through the official data.gouv dataset API, stores the gzip files immutably under
`data/raw/meteo/`, and writes a SHA-256 metadata sidecar for every resource.

Eight geographically distributed stations are fixed in `configs/weather_stations.yaml` after
full 2016–2024 coverage profiling. Download and build with:

```bash
uv run --no-editable powercast-meteo download
uv run --no-editable powercast-meteo build
```

The canonical station grid preserves missing temperature observations and their Météo-France
quality codes. The national series is the unweighted hourly median of non-doubtful station
temperatures, accompanied by station counts; no weather value is imputed. The climatology
archive does not expose historical publication timestamps, so later operational features must
apply an explicit availability assumption and must not treat observation time as proof of
availability at the forecast origin.

After setting `POWERCAST_DATABASE_URL`, load the three canonical weather tables with:

```bash
uv sync --extra postgres
uv run --no-editable powercast-meteo load-postgres
```

## EDA and external 2026 heat case study

The executed core notebooks use only the frozen 2016–2024 target and weather archives:

- `notebooks/01_data_quality.ipynb` audits timestamp, missingness, station, and source-quality
  evidence;
- `notebooks/02_eda.ipynb` describes demand, temperature, and calendar relationships without
  using 2024 to choose features or models.

The exploratory 2026 extreme-heat analysis is deliberately isolated from that benchmark. Its
configuration, immutable recent-source snapshots, derived artifacts, quality report, and
notebook all live in separate `case_study_2026` locations. Reproduce the snapshot build and
notebook with:

```bash
uv run powercast-case-study-2026 all
uv run python scripts/build_2026_case_study_notebook.py
uv run jupyter execute notebooks/03_2026_heatwave_case_study.ipynb --inplace
```

The case study combines RTE consolidated observations with the non-overlapping rolling
real-time continuation and retains the RTE status on every hourly row. It compares complete
UTC days only, uses the same eight-station temperature median and half-hour-to-hour target
definition as the benchmark, and does not write to the core artifacts or PostgreSQL tables.
It is descriptive external evidence only: it must not influence feature selection,
hyperparameters, or the untouched 2024 final evaluation.

## French calendar ingestion

Calendar labels come from the government's official metropolitan
[public-holiday API](https://calendrier.api.gouv.fr/) and the Ministry of Education's
[school-calendar dataset](https://data.education.gouv.fr/explore/dataset/fr-en-calendrier-scolaire/).
The current school open-data export starts at 2017–2018 for Zones A/B/C, so the required
2015–2016 and 2016–2017 intervals are reviewed transcriptions of the official archived
Ministry calendars listed in `configs/calendar.yaml`; those PDFs are downloaded and
checksum-preserved with the machine-readable sources.

Download and build the calendar with:

```bash
uv run --no-editable --refresh-package powercast powercast-calendar download
uv run --no-editable --refresh-package powercast powercast-calendar build
```

`calendar_day.date_local` is a French civil `DATE`, not an instant. School interval UTC
timestamps must convert exactly to midnight in `Europe/Paris`; the local departure date is
included and the morning return date is excluded. Universal (`-`) and pupil (`Élèves`)
records are used, while teacher-only summer intervals are excluded. The table covers 3,289
local dates through 2025-01-01 because the final RTE hour, 2024-12-31 23:00 UTC, has local
date 2025-01-01. Later features must convert each target timestamp from UTC to
`Europe/Paris` before joining on `date_local`.

This source describes scheduled school vacations and bridge days. It does not represent
unexpected closures such as pandemic closures. No calendar label is inferred or imputed.

After setting `POWERCAST_DATABASE_URL`, load the canonical daily table idempotently:

```bash
uv sync --extra postgres
uv run --no-editable powercast-calendar load-postgres
```

## Feature-engineering readiness

The forecasting information contract is frozen in `configs/forecast_contract.yaml` and
explained in `docs/forecast_information_contract.md`. It defines hourly UTC origins, 24
elapsed-hour horizons, target-based temporal folds, definitive-only primary targets, and
source-specific availability timestamps.

Run the pre-feature gate with:

```bash
uv run powercast-feature-readiness
```

The operational v1 contract permits an RTE load hour only from the following UTC hour and
applies a conservative 48-hour lag to historical Météo-France observations because the bulk
archive has no per-observation publication timestamps. Future realized weather, target/load
imputation, random splits, 2024-driven selection, and 2026 case-study-driven selection are
prohibited. The readiness command validates all canonical grids, calendar coverage, warm-up
history, folds, and these leakage controls before writing a machine-readable report.

## Leakage-safe feature matrix v1

The implemented feature contract is `configs/feature_spec_v1.yaml`, with full semantics in
`docs/feature_spec_v1.md`. Build it only after the readiness gate passes:

```bash
uv run --no-editable powercast-features build
```

The output has one row per `(origin_ts_utc, horizon_hours)` for every 2017–2024 target and
elapsed horizon 1–24. Its predictor allow-list contains target-calendar fields, strictly
origin-available load lags/windows, conservatively delayed historical weather, and an annually
frozen prior-source temperature climatology. Labels and quality fields remain metadata.

Generated artifacts include the Parquet matrix, a resolved and checksummed JSON specification,
a per-feature availability-provenance table, and a machine-readable quality report under
`reports/`. Missing source values remain missing. In particular, target-relative load lag 24 is
unavailable at horizon 24 under the one-hour load-availability rule; it is explicitly masked and
never replaced with the origin-hour target.

## Regional classical-model comparison

The development runner compares weekly naive, both existing pooled Ridge variants,
per-region Ridge, ARIMA(2,1,0), and daily SARIMA(1,0,0)(1,0,0,24). It reuses notebook 04's
regional inputs and features while enforcing a fitting-label cutoff before the earliest
validation origin. Classical parameters remain fixed within each fold; causal states update
as load becomes available. The 2024 regional source is never opened.

```bash
uv run powercast-regional-benchmark --pilot
uv run powercast-regional-benchmark
uv run python scripts/run_regional_parameter_study.py
uv run python scripts/build_classical_benchmark_notebook.py
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/05_classical_model_comparison.ipynb
```

See [the benchmark specification](docs/regional_classical_benchmark.md) for fixed model
orders, fold-boundary handling, coverage/failure reporting, and reproduction details.
Results are separate from notebook 04 under `reports/regional_classical_benchmark/`.
Existing output directories must be archived or a new configured directory chosen before reruns.

Notebook 05 also provides observed-versus-forecast panels, regional and horizon comparisons,
paired weekly error distributions, and parameter-sensitivity plots, exported as PNG and PDF.
The separate bounded parameter study runs before executing the extended notebook.
It uses the corrected cutoff, validates only on 2021–2023, and keeps the full
benchmark's parameters unchanged. See the specification for its region/horizon scope.

## Improved SARIMA and combined forecasts

Notebook 06 expands the improved SARIMA to all 12 regions and 24 horizons, and evaluates
fixed rules using SARIMA at horizons 1–4 and regional Ridge at 5–24. It reuses the original
forecast columns and nine audited fits, then fits the remaining region/year combinations.
The experiment checkpoints progress and leaves the original benchmark unchanged.

```bash
uv run python -m powercast.evaluation.combined
uv run python scripts/build_combined_forecast_notebook.py
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/06_improved_sarima_and_combined_forecasts.ipynb
```

See [the combined-forecast experiment](docs/regional_combined_forecast.md) for provenance,
resume commands, visual diagnostics, and the development-selection caveat.

## Saved regional Ridge and weather ablation

The first replay bundle packages Île-de-France's 24 horizon-specific Ridge pipelines,
including fitted scaling and encoding. A separate process can load the bundle and reproduce
the existing benchmark from a small context containing historical demand and target calendar.
The regional weather experiment compares two new candidates on identical training and
evaluation rows, keeping alpha 100 and the original 48-hour weather delay.

```bash
uv run python -m powercast.models.regional_ridge --region 11 --fold validation_2023 --output artifacts/regional_ridge/ile_de_france_2023
uv run python -m powercast.serving.regional_ridge --bundle artifacts/regional_ridge/ile_de_france_2023 --context artifacts/regional_ridge/ile_de_france_2023/example_context.parquet --origin 2023-01-10T00:00:00Z --output reports/regional_ridge_replay/my_predictions.csv
uv run python -m powercast.evaluation.regional_weather
uv run python scripts/plot_regional_weather_comparison.py
```

Existing bundles and experiment directories are not overwritten. Choose new output paths
for reruns. See [the learning guide](docs/regional_ridge_replay.md) for serialization,
inference, controlled comparisons, commands, exercises, and current replay limitations.
Generated weather findings and PNG/PDF plots live in `reports/regional_weather_comparison/`.

## Application

See [Run the application](#run-the-application) and [the application guide](docs/control_tower.md).
The earlier research API endpoints (Ridge replay, regional experiments, frozen-evidence views)
remain available at <http://127.0.0.1:8000/docs> when their artifacts are present.

## Chronos-2 zero-shot benchmark

[Notebook 07](notebooks/07_chronos2_zero_shot.ipynb) is the original Colab experiment.
[The benchmark note](docs/chronos2_benchmark.md) compares Chronos-2 with the active LightGBM
release on the same cohort, using data that neither model had seen. Chronos-2 runs in an overlay,
so `uv.lock` and the frozen release stay unchanged:

```bash
uv run --with chronos-forecasting==3.0.0 --with torch==2.15.0 --with transformers==5.27.1 \
    python scripts/run_chronos2_benchmark.py --end 2026-12-12T00:00Z
```

## Layout

```text
configs/        Version-controlled source and experiment configuration
data/raw/       Immutable official downloads
data/sample/    Small redistribution-safe examples
docs/           Methodology and data documentation
notebooks/      Exploration only
reports/        Generated analysis
artifacts/      Generated model outputs
sql/            Database definitions
src/powercast/  Installable Python package
tests/          Automated tests
```
