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

The first pipeline reads RTE's national consolidated-and-definitive éCO2mix dataset from
the official ODRÉ API. Download one UTC day and validate it with:

```bash
uv run powercast-rte download --start 2024-01-01 --end 2024-01-02
uv run powercast-rte validate data/raw/rte/eco2mix-national-cons-def_20240101_20240102.csv
```

The downloader treats the end date as exclusive, writes through a temporary file, verifies
the source schema, and creates a checksum metadata sidecar. Raw downloads are immutable and
ignored by Git.

To download the complete modelling source period in monthly chunks:

```bash
uv run powercast-rte download --start 2016-01-01 --end 2025-01-01 --monthly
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
