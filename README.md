# French Electricity Demand Forecasting Platform

A reproducible project for forecasting metropolitan French electricity demand over the
next 24 elapsed hours. The methodological contract lives in
[`PROJECT_SPEC.md`](PROJECT_SPEC.md).

## Setup

Requirements: [`uv`](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest
```

`uv` reads `.python-version`, creates `.venv`, installs the project in editable mode, and
uses the committed `uv.lock` for reproducible resolution.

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
