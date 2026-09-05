# Learning milestone: a saved Ridge model and a controlled weather experiment

The first packaged model forecasts Île-de-France at all 24 horizons for historical
development origins. This is a replay component for the future platform. It has no live
data connection, API, database persistence, or deployment yet.

The regional experiment remains separate from the original national specification.
Population stays reporting-only. Final 2024 targets stay outside these experiments.

## What was added and why

| File | Responsibility | Concept to learn |
| --- | --- | --- |
| `src/powercast/models/regional_ridge.py` | Fit the existing pipeline and export 24 models | Training is separate from prediction |
| `src/powercast/serving/regional_ridge.py` | Prepare replay inputs, load the bundle, and predict | Serialization, inference, and input validation |
| `src/powercast/evaluation/regional_weather.py` | Compare regional Ridge with/without weather | A controlled feature ablation |
| `configs/regional_weather_comparison.yaml` | Freeze the comparison choices | Configuration is part of an experiment |
| `scripts/plot_regional_weather_comparison.py` | Generate source-backed visual evidence | Inspect results across horizons and regions |

The existing regional feature builder, scaler, encoder, Ridge solver, availability rules,
alpha 100, and corrected fitting cutoff are reused. In particular, the feature named
`load_change_latest_vs_24h_mw` still compares `y[o-1]` with `y[o-24]`: 23 hours apart.
Its semantics are preserved so packaging can be checked against the original benchmark.

## 1. Train and save

From the repository root, in the project's development environment:

```bash
uv run python -m powercast.models.regional_ridge \
  --region 11 \
  --fold validation_2023 \
  --output artifacts/regional_ridge/ile_de_france_2023 \
  --example-origin 2023-01-10T00:00:00Z
```

The delivered directory already exists. To repeat training, choose a new output directory;
the command will not overwrite a bundle. The native interpreter described in the classical
benchmark documentation can replace `uv run python` on this Mac.

The bundle contains:

- `models.joblib`: 24 fitted scikit-learn pipelines, each including preprocessing and Ridge;
- `manifest.json`: region, feature schema, fold, alpha, training audits, package versions,
  source/code hashes, and artifact checksums;
- `example_context.parquet`: 193 UTC rows from `o−168h` through `o+24h`;
- `example_expected.csv`: predictions from the in-memory models before serialization.

**Serialization** means writing fitted objects to disk so a later Python process can reuse
them. The scaler's learned means/scales and the model's coefficients travel together.
Recalculating the scaler from a small prediction request would change the model's inputs.

The example contains 168 historical load observations and future calendar information.
All demand labels at or after issuance are removed. It contains no population or weather
columns. The original data loader still supplies training context, but inference only
needs this small prepared context and the model bundle.

Joblib artifacts are loaded only from locally trusted bundles; checksums detect accidental
changes, not whether an untrusted file is safe. The loader checks fitted feature names,
the shared feature-builder hash, and the scikit-learn/NumPy/pandas/joblib versions.
Use the recorded environment or retrain into a new bundle after changing dependencies.

## 2. Predict in a fresh process

```bash
uv run python -m powercast.serving.regional_ridge \
  --bundle artifacts/regional_ridge/ile_de_france_2023 \
  --context artifacts/regional_ridge/ile_de_france_2023/example_context.parquet \
  --origin 2023-01-10T00:00:00Z \
  --output reports/regional_ridge_replay/my_predictions.csv
```

This command loads fitted pipelines; it does not retrain or read the raw archives. It
returns region, issuance timestamp, target timestamp, horizon, demand prediction in MW,
and a model ID derived from the manifest. Choose a fresh output filename for each exercise.

The context is a prepared input contract, not an arbitrary CSV of demand: it must include
the calendar columns documented in `features/regional.py` and the complete UTC grid. The
serving function masks unavailable labels again and recomputes rolling averages using
the permitted history. It rejects missing required features, duplicate/missing grid rows,
timezone-free origins, origins before the training cutoff, and protected 2024 targets.

**Exercise:** compare `my_predictions.csv` with `example_expected.csv`. The 24 numerical
predictions should agree up to floating-point CSV rounding. Then make a copy of the
context, remove the last available load observation, and confirm prediction raises a clear
error. Do not edit the original bundle files; their checksums are verified.

## 3. Test weather fairly

```bash
uv run python -m powercast.evaluation.regional_weather
uv run python scripts/plot_regional_weather_comparison.py
```

The experiment uses all 12 regions, all 24 horizons, and validation years 2021–2023.
The original full benchmark's evaluation mask and six forecast columns are retained.
Alpha stays 100; no new parameter tuning or external source is needed.

The two new candidates train on exactly the same rows: rows with every demand, calendar,
and delayed weather predictor available. The control fits demand/calendar only; the
challenger also fits the five existing temperature features. This is a **feature ablation**:
hold the training data and model settings fixed, and change the feature set.

The existing regional Ridge forecast is retained as a third reference. If it differs from
the new no-weather control, that difference reflects the changed training support, not a
weather contribution. There are 864 region/year/horizon pairs and 1,728 newly fitted pipelines.

Temperature is still delayed by 48 hours and represented by one station per region. This
experiment does not measure the potential of issued weather forecasts or more representative
regional weather aggregation. It cannot establish population's predictive value either.

The output directory is `reports/regional_weather_comparison/`. A completion summary is
written after all partitions, scores, fit audits, and source checks pass. For a fresh rerun,
copy the configuration, choose a new output directory, and pass `--config your-config.yaml`.

## 4. Read the evidence

The generated `findings.md` and PNG/PDF figures report overall scores, horizon profiles,
regional weather-minus-control differences, and a calendar-selected forecast example.
The primary comparison is weather versus the matched-training control. A negative WAPE
difference means adding weather reduced absolute error on the common evaluation rows.

Chart contract: Matplotlib PNG/vector PDF, existing project palette, neutral descriptive
titles, and explicit units/scope. Horizon and example lines each have 24 points; the
regional signed bar chart has 12 regions and a zero reference. Solid/dashed/dotted lines
distinguish models without relying on colour. Inspect every exported chart before handoff.

## 5. Verify and understand the boundaries

```bash
uv run pytest tests/models/test_ridge_bundle.py tests/evaluation/test_regional_weather.py
```

Tests check that research and replay features agree, future demand cannot affect a replay
prediction, a fresh process reproduces predictions after loading, and invalid/missing inputs
are rejected. When generated evidence is present, artifact tests independently reconcile
all 72 weather partitions and compare the real bundled example against the original benchmark.

The completed run passed all 76 tests. New Python files pass Ruff lint and formatting checks.
Repository-wide Ruff still reports the same 344 pre-existing findings in notebooks 02/04 and
the PDF documentation utility; whole-repository formatting also has pre-existing failures.
Those checks must be addressed before treating the whole repository's CI as passing.
Synthetic unit tests run without generated datasets; the optional artifact checks run when
the local experiment outputs are present.

The delivered weather comparison reduced matched-control WAPE from 4.5933% to 4.5770%,
with lower WAPE in all 12 regional and three yearly summaries and 96/154 complete weeks.
See [the generated findings](../reports/regional_weather_comparison/findings.md) for metric
definitions, the common cohort, and plots. This modest development improvement does not
automatically replace the packaged baseline.

The next platform milestone is a small API around this inference function. Before live
operation, the project also needs fresh regional snapshots, measured data availability,
current calendar coverage, and an explicit retraining/release policy. Historical finalized
data and delayed archived weather remain proxies; no live performance is claimed here.
