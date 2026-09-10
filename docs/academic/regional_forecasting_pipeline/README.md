# Regional forecasting pipeline: historical academic report

This PDF preserves an earlier, incomplete-development snapshot. Its model leaderboard and
execution statements are historical. Use the [current release index](../../../reports/regional_release_v2/index.html)
and [amendment guide](../../source_quality_amendment.md) for the completed development selection,
amended final evaluation and current pilot status. Do not use this PDF as a current release decision.


This dated LaTeX report explains the regional v2 pipeline mathematically and pairs the
method with saved development evidence. The PDF is a snapshot, not a final release decision.
Read `evidence/snapshot.json` for the capture timestamp, Git commit and source checksums.

## Compile the included source

From this directory:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The included vector figures make compilation independent of raw data, Python and model
training. A full TeX Live installation supplies the Times-style text/math fonts, TikZ,
booktabs, microtype and other packages used by the source. The final delivered copy is
`output/pdf/regional_forecasting_pipeline.pdf` relative to the repository root.

## Regenerate the evidence and figures

Use the project's native Python training environment from the repository root:

```bash
python docs/academic/regional_forecasting_pipeline/build_figures.py
```

The builder reads only existing 2017–2023 development data, 2021–2023 candidate predictions,
Ridge tuning evidence, a transactionally consistent read-only Optuna snapshot, and the
matched weather comparison. It neither fits models nor changes scientific artifacts.
It never reads protected 2024 demand. The incomplete-study narrative is guarded: if a
freeze exists, review and update the narrative before regenerating this snapshot.

The project training dependencies are sufficient for figure generation. `latexmk` and
Poppler are document-build tools and have not been added to the forecasting package's
runtime dependencies. `build_figures.py` uses pandas, NumPy and Matplotlib; the interval
illustration calls the existing calibrator and independently checks 72 as-of quantiles.

## Evidence and chart scope

- `evidence/model_comparison.csv`: all eight completed candidates, all 24 horizons, twelve
  regions and validation years 2021–2023; independently reconciled against the manifests.
- `evidence/region_year_horizon_sums.csv`: sufficient statistics behind disaggregated plots.
- `evidence/exploratory_paired_bootstrap.csv`: paired seven-day origin blocks, with all regions
  and horizons kept together; 1,000 resamples, seed 42; development evidence only.
- `evidence/lightgbm_trials_snapshot.csv`: completed and unfinished trial states at capture;
  scores cover screening horizons 1, 4, 12 and 24, not the full-horizon comparison.
- `evidence/interval_diagnostic_2023_region11.csv`: an explicitly separate development
  illustration for region 11, seeded with chronological out-of-sample late-2022 residuals.
- `evidence/chart_contracts.json`: question, scope, intended interpretation and encoding
  policy for each figure.

All plotted quantitative figures use actual project data. The numerical aggregation and
interval arithmetic examples in the prose are explicitly illustrative. The single-origin
curve and 3D views use 2023-01-10 00:00 UTC, fixed for explanation before inspecting errors.
The radar uses complete development-period regional WAPE; polygon area is not a score.

## Verification and layout

The builder asserts common eligible cohorts, finite predictions and agreement with stored
primary scores. The report uses A4 pages, 25 mm margins, 11 pt body text, 1.13 line spacing,
spaced equations, restrained tables, vector figures and linked references. Rendered-page
inspection and build checks are recorded in `verification.json`.

## Learning note

**What changed:** added a mathematical report, figure builder and auditable plot data.

**Why:** separates definitions, implementation choices, development findings and pending
release evidence so that the pipeline can be studied and explained accurately.

**How verified:** recomputed metrics from saved rows, matched cohorts across candidates,
checked interval quantiles, linted the builder, compiled LaTeX and inspected rendered pages.

**Exercise:** use two regions with different demand totals to calculate equal-region WAPE
and aggregate WAPE. Explain why both are correct but encode different priorities. Then
trace a 10:00-origin, +4-hour prediction back to every required input timestamp.
