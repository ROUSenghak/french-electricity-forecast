"""Build the reader-facing companion to the regional classical benchmark."""

import json
import subprocess
import sys
from pathlib import Path

import nbformat as nbf


def visual_cells():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    return [
        md("""## Visual evidence

The full-benchmark figures below use saved out-of-sample predictions on the same common
eligibility mask. Black is observed demand; blue is the forecast; orange is signed error.
These are development diagnostics, not a final holdout evaluation.

### 7. Choose examples before looking at errors

The examples use Île-de-France and fixed UTC calendar windows: the second Monday of
January, the second Monday of July, and Christmas week in 2023. No window is selected
by model performance. Change `REGION`, `FOLD`, or `WINDOWS` here to explore another
development example. All six panels in a figure share demand and error scales.
Missing or ineligible forecasts appear as gaps, never interpolated lines."""),
        code("""from powercast.evaluation.visual_evidence import (
    bias_diagnostics,
    build_weekly_evidence,
    closeness,
    horizon_comparison,
    innovation_diagnostics,
    origin_trajectory,
    paired_differences,
    parameter_figures,
    read_predictions,
    stability,
    week_overlay,
)

FIGURES = RESULTS / "visual_evidence"
FIGURES.mkdir(parents=True, exist_ok=True)
STUDY = ROOT / "reports/regional_classical_benchmark/parameter_study"
REGION = "11"
FOLD = "validation_2023"
WINDOWS = ["2023-01-09T00:00:00Z", "2023-07-10T00:00:00Z", "2023-12-25T00:00:00Z"]
ORIGIN = "2023-01-10T00:00:00Z"
forecast_24h = read_predictions(RESULTS, FOLD, 24, REGION)
forecast_1h = read_predictions(RESULTS, FOLD, 1, REGION)"""),
        md("""### 8. Does the forecast follow the observed curve?

Each left panel overlays a model's 24-hour-ahead forecast with actual demand. Its right
panel exposes errors that can be difficult to see on the demand scale. Above zero means
overprediction; below zero means underprediction. These weekly curves join forecasts
issued at different origins, always at the same horizon."""),
        code("""for start in WINDOWS:
    week_overlay(forecast_24h, start, FIGURES)
    plt.show()"""),
        md("""Compare the same winter week at a one-hour horizon. This holds region and target
window fixed while changing how far ahead the forecast was issued."""),
        code("""week_overlay(forecast_1h, WINDOWS[0], FIGURES)
plt.show()"""),
        md("""### 9. What was forecast at one particular moment?

Every blue point in these panels was issued at the same origin. The orange vertical line
marks issuance; the dotted black continuation is what happened afterward. Load labelled
at the origin itself was not yet available to the model. Compare peak timing and how
the model's trajectory develops across all 24 future horizons."""),
        code("""origin_trajectory(RESULTS, FOLD, REGION, ORIGIN, FIGURES)
plt.show()"""),
        md("""### 10. How close are predictions to observations across a whole year?

Each hexagon counts common-eligible hours at horizon 24 for the selected region and year.
The diagonal represents perfect prediction; below it means underprediction. Equal axes
and shared density scaling make the six panels comparable. Regional panels avoid the
misleading correlation that can arise simply by mixing large and small regions."""),
        code("""closeness(forecast_24h, FIGURES)
plt.show()"""),
        md("""### 11. Does the model choice depend on horizon, region, or year?

The lower horizon panel measures the difference from regional Ridge in WAPE percentage
points. The regional heatmap compares every challenger with weekly naive. Yearly dots
show three observed validation outcomes, not uncertainty intervals."""),
        code("""horizon_comparison(RESULTS, FIGURES)
plt.show()
stability(RESULTS, FIGURES)
plt.show()"""),
        md("""### 12. Are small improvements consistent across weeks?

Recompute weekly error numerators and denominators from all 72 prediction partitions,
and reconcile them with the full benchmark totals before plotting. WAPE is a ratio of
sums, never an average of hourly percentage errors. Each pair uses the same rows.

The boxes show the median and middle 50% of weekly differences; whiskers extend to the
most extreme values within 1.5 interquartile ranges, with outliers plotted separately.
Only complete Monday–Sunday UTC calendar weeks are plotted; missing observations still
follow common eligibility. Negative means the first model has lower WAPE. The panels
use separate scales to expose the small weather difference. These distributions are
descriptive evidence, not independent samples or a test of statistical significance."""),
        code("""weekly = build_weekly_evidence(RESULTS, FIGURES)
paired_differences(weekly, FIGURES)
plt.show()
display(pd.read_csv(FIGURES / "paired_weekly_summary.csv").round(4))"""),
        md("""### 13. Where do forecasts systematically overpredict or underpredict?

Signed bias is `forecast − actual` in MW, pooled across regional forecast rows. The
hour-of-day view uses Europe/Paris civil time. The season and hour panels have separate
colour scales. Small average bias can hide large positive and negative errors."""),
        code("""bias_diagnostics(RESULTS, FIGURES)
plt.show()"""),
        md("""### 14. What supports the parameter choices?

This is a **separate bounded sensitivity study**, specified in
`configs/regional_parameter_study.yaml`. It reuses the corrected fitting cutoff and
2017-onward expanding training windows, with full validation years 2021–2023:

- Ridge: all 12 regions, all three Ridge variants, seven alphas, horizons 1, 4, 12, 24.
- Classical models: regions 11, 24, 93, five specified orders, the same four horizons.

These cohorts are different: do not compare their aggregate scores as if they were a
single leaderboard. The scope is not an exhaustive parameter search. Ridge alpha 100
and the original orders remain unchanged in the full benchmark. Notebook 04's older
alpha sweep is historical evidence; the new curves use the corrected protocol.

Reproduce the study first with `uv run python scripts/run_regional_parameter_study.py`.
It requires a fresh configured output directory; notebook execution itself never retrains."""),
        code("""study_summary = json.loads((STUDY / "study_summary.json").read_text())
assert study_summary["scope"] == "bounded_development_sensitivity"
assert not study_summary["protected_2024_opened"]
for path, expected in study_summary["source_sha256"].items():
    assert sha256_file(ROOT / path) == expected, f"Changed study source: {path}"
study_audit = pd.read_json(STUDY / "fit_audit.json")
successful = study_audit.loc[study_audit.converged]
assert (pd.to_datetime(successful.latest_fit_label_available_ts_utc, utc=True)
        <= pd.to_datetime(successful.fit_origin_ts_utc, utc=True)).all()
print("Nonconverged study fits:", int((~study_audit.converged).sum()))
parameter_figures(STUDY, FIGURES)
plt.show()
display(pd.read_csv(FIGURES / "ridge_grid_minima.csv"))"""),
        md("""Read the alpha curves for broad flat regions as well as their lowest points.
The alpha-by-horizon heatmaps show excess WAPE above the best *tested* alpha in each
column; a tiny difference is weak evidence for preferring one precise value. The order
heatmap reports actual validation WAPE and marks incomplete fits as FAILED. The cost
plot sums fitting seconds, including optimizer recovery; parallel wall time is different.
Grid minima are exploratory and do not trigger automatic parameter replacement."""),
        md("""### 15. Do classical models leave temporal structure unexplained?

These are standardized **one-step training innovations**, reconstructed using the fitted
parameters for Île-de-France's 2023 validation fold. The first 168 training hours are
omitted for initialization. Missing hours retain their place in the UTC grid; conservative
missing-value autocorrelation is used. No white-noise significance bands are asserted.
These diagnostics are not the overlapping 1–24-hour validation forecast errors.

Persistent autocorrelation suggests structure worth investigating, but diagnostics alone
do not select a model. Use chronological validation performance to assess candidates.
[Forecasting: Principles and Practice — diagnostics](https://otexts.com/fpp3/diagnostics.html)."""),
        code("""innovation_diagnostics(STUDY, FIGURES)
plt.show()
print("Exported", len(list(FIGURES.glob("*.png"))), "PNG/PDF figures to", FIGURES)"""),
    ]


def build_notebook():
    notebook = nbf.v4.new_notebook()
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    notebook.cells = [
        md("""# Regional forecasting: classical models versus Ridge

## tl;dr

This notebook reads the reproducible, corrected-cutoff comparison of weekly naive,
pooled Ridge, regional Ridge, ARIMA and daily SARIMA. The table below is generated
from the executed full development run; no 2024 targets are used.

The classical orders are fixed diagnostic candidates. Ridge's alpha was selected in
previous development work, so these results are not a fresh, untouched test score."""),
        code("""from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from powercast.visualization import set_research_style

set_research_style()
RESULTS = ROOT / "reports/regional_classical_benchmark/full"
LABELS = {
    "weekly_naive": "Weekly naive",
    "ridge_calendar_load": "Pooled Ridge: calendar + load",
    "ridge_calendar_load_weather": "Pooled Ridge: + delayed weather",
    "regional_ridge_calendar_load": "Regional Ridge: calendar + load",
    "arima_210": "ARIMA(2,1,0)",
    "sarima_100_100_24": "SARIMA(1,0,0)(1,0,0,24)",
}
summary = json.loads((RESULTS / "experiment_summary.json").read_text())
assert summary["scope"] == "full_development"
assert summary["protected_2024_opened"] is False
metrics = pd.read_csv(RESULTS / "overall_metrics.csv").sort_values("wape_percent")
assert summary["complete_comparison"], "Inspect failed fits before comparing model ranks"
assert metrics["comparison_complete"].all()
display(metrics[["model", "wape_percent", "mae_mw", "rmse_mw", "bias_mw",
                 "macro_region_wape_percent", "forecast_coverage"]].round(3))
reference = metrics.set_index("model").loc["weekly_naive", "wape_percent"]
best = metrics.iloc[0]
print(f"Lowest development WAPE: {best['model']} at {best['wape_percent']:.3f}%.")
print(f"Relative WAPE reduction against weekly naive: "
      f"{100 * (1 - best['wape_percent'] / reference):.1f}%.")"""),
        md("""## Context & Methods

The question is whether classical temporal dynamics improve the existing regional
forecasting experiment. Each of 12 regions is forecast hourly at horizons 1–24.
Training begins in 2017; expanding folds validate on 2021, 2022 and 2023.

### Key Assumptions

- All models fit only labels available before the earliest origin in each fold.
  This corrects notebook 04's target-year boundary issue; use the new scores for comparisons.
- At origin `o`, available load ends at `o-1h`. ARIMA/SARIMA forecast steps 2–25
  therefore correspond to this project's horizons 1–24.
- Classical states update with available observations, while fitted parameters remain fixed.
- Missing load remains explicit; the classical filter handles missing observations internally.
- Common eligibility uses observed targets and the existing full Ridge input allow-list.
  Forecast failures retain their denominator and invalidate a complete comparison.
- Temperature observations have a 48-hour delay. Population is only a reporting denominator.
- Historical final load is a vintage proxy, not a reconstruction of real-time revisions.
- Daily SARIMA has a 24-hour UTC period, not a DST-adjusted French civil-day period.

The implementation and exact reproduction commands are in
[`docs/regional_classical_benchmark.md`](../docs/regional_classical_benchmark.md).
ARIMA is (2,1,0); SARIMA is (1,0,0)(1,0,0,24). No order search was performed."""),
        md("""## Data

### 1. Verify scope and provenance

Sources are the immutable 2017–2023 regional RTE extracts, canonical regional station
weather and calendar artifacts, and INSEE reporting population. The loader verifies RTE
checksums and preserves the original DST quarantine and missing-hour policies."""),
        code("""from powercast.data.manifest import sha256_file

for path, expected in summary["source_sha256"].items():
    assert sha256_file(ROOT / path) == expected, f"Changed source: {path}"
assert len(summary["regions"]) == 12
assert len(summary["folds"]) == 3
for fold in summary["folds"]:
    end = pd.Timestamp(fold["validation_end_utc_exclusive"])
    assert end <= pd.Timestamp("2024-01-01T00:00:00Z")
display(pd.read_csv(RESULTS / "input_quality.csv"))
print("Runtime versions:", summary["versions"])
print("Total benchmark seconds:", round(summary["runtime_seconds"], 1))"""),
        md("### 2. Check fitting cutoffs, convergence and forecast coverage"),
        code("""audit = pd.read_json(RESULTS / "fit_audit.json")
cutoff = pd.to_datetime(audit["fit_origin_ts_utc"], utc=True)
available = pd.to_datetime(audit["latest_fit_label_available_ts_utc"], utc=True)
assert available.le(cutoff).all()
assert audit["converged"].all()
coverage = pd.read_csv(RESULTS / "coverage.csv")
display(coverage.groupby("model")[["observed_target_rows", "common_eligible_rows",
        "forecasts_on_observed_targets", "forecasts_on_common_rows"]].sum())
display(audit.groupby("model")[["fit_seconds", "filter_and_forecast_seconds"]].sum().round(2))
warning_rows = audit.loc[audit["warnings"].fillna("").ne(""),
                       ["model", "region_code", "fold", "warnings"]]
print(f"Fits with recorded warnings: {len(warning_rows)}")
if not warning_rows.empty:
    display(warning_rows.head(10))"""),
        md("""## Results

### 3. Overall error

WAPE pools absolute errors and actual load across the same eligible rows for all models.
Lower is better. These are regional observation-level scores, not a forecast of national load."""),
        code("""fig, ax = plt.subplots(figsize=(10.5, 5))
ordered = metrics.sort_values("wape_percent", ascending=False)
bars = ax.barh(ordered["model"].map(LABELS), ordered["wape_percent"], color="#2F6690")
ax.bar_label(bars, fmt="%.2f", padding=5)
ax.set(xlabel="Development WAPE (%) — lower is better",
       title="Regional forecast comparison, 2021–2023")
ax.set_xlim(left=0)
fig.tight_layout()
fig.savefig(RESULTS / "overall_wape.png", dpi=160, bbox_inches="tight")
plt.show()"""),
        md("### 4. How errors grow with horizon"),
        code("""by_horizon = pd.read_csv(RESULTS / "metrics_by_horizon.csv")
fig, ax = plt.subplots(figsize=(11, 6))
for model, rows in by_horizon.groupby("model"):
    ax.plot(rows["horizon_hours"], rows["wape_percent"], label=LABELS[model])
ax.set(xlabel="Forecast horizon (elapsed hours)", ylabel="WAPE (%)",
       title="Forecast error across the next 24 hours", xlim=(1, 24))
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
fig.tight_layout()
fig.savefig(RESULTS / "wape_by_horizon.png", dpi=160, bbox_inches="tight")
plt.show()"""),
        md("### 5. Stability across validation years and regions"),
        code("""by_fold = pd.read_csv(RESULTS / "metrics_by_fold.csv")
display(by_fold.pivot(index="model", columns="fold", values="wape_percent").round(3))
by_region = pd.read_csv(RESULTS / "metrics_by_region.csv", dtype={"region_code": str})
display(by_region.pivot(index="region_code", columns="model", values="wape_percent").round(3))"""),
        md("### 6. Seasonal and holiday differences"),
        code("""seasonal = pd.read_csv(RESULTS / "metrics_by_season.csv")
display(seasonal.pivot(index="model", columns="season", values="wape_percent").round(3))
holidays = pd.read_csv(RESULTS / "metrics_by_target_is_public_holiday.csv")
holiday_table = holidays.pivot(
    index="model", columns="target_is_public_holiday", values="wape_percent"
).rename(columns={False: "Other days", True: "Public holidays"})
display(holiday_table.round(3))"""),
        md("""## Takeaways

The following comparisons are computed from saved predictions, not assumed model rankings.
They describe this fixed development experiment; they do not establish that a whole model
family is universally better. Region-specific estimation, calendar inputs, and model dynamics
all differ across parts of the comparison."""),
        code("""scores = metrics.set_index("model")["wape_percent"]
for challenger, reference in [
    ("arima_210", "weekly_naive"),
    ("sarima_100_100_24", "weekly_naive"),
    ("regional_ridge_calendar_load", "ridge_calendar_load"),
    ("ridge_calendar_load_weather", "ridge_calendar_load"),
]:
    difference = scores[challenger] - scores[reference]
    print(f"{challenger} minus {reference}: {difference:+.3f} WAPE percentage points")
print("Negative differences mean improvement.")
winners = by_horizon.loc[by_horizon.groupby("horizon_hours")["wape_percent"].idxmin()]
for model, rows in winners.groupby("model"):
    print(f"Lowest development WAPE at horizons {rows.horizon_hours.tolist()}: {LABELS[model]}")
print("No 2024 targets were used for fitting, selection, or evaluation.")
paired = pd.read_csv(FIGURES / "paired_weekly_summary.csv")
for row in paired.itertuples():
    print(f"{row.comparison}, {row.horizon_band}: first model better in "
          f"{row.fraction_weeks_first_better:.1%} of {row.weeks} complete calendar weeks.")
study_scores = pd.read_csv(STUDY / "overall_metrics.csv")
for model, rows in study_scores.loc[study_scores.cohort.eq("ridge_12_regions")].groupby("model"):
    best_alpha = rows.loc[rows.wape_percent.idxmin()]
    benchmark_alpha = rows.loc[rows.alpha.eq(100)].iloc[0]
    gap = benchmark_alpha.wape_percent - best_alpha.wape_percent
    print(f"{model}: grid minimum alpha {best_alpha.alpha:g}; "
          f"alpha 100 is {gap:.4f} WAPE pp higher on the four study horizons.")"""),
        md("""The horizon-specific winners motivate a future combination experiment.
No such combined model was selected or evaluated in this notebook.

Next experiments can add calendar regressors to SARIMAX, multiple seasonal Fourier
terms with ARIMA errors, a wider order search, or nonlinear models. Choose their scope
from development diagnostics and keep the final 2024 evaluation separate.

References: [state updates and forecasting](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_forecasting.html),
[missing observations](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_sarimax_internet.html),
[multiple seasonality](https://otexts.com/fpp3/complexseasonality.html)."""),
    ]
    insertion = next(
        i for i, cell in enumerate(notebook.cells) if cell.source.startswith("## Takeaways")
    )
    notebook.cells[insertion:insertion] = visual_cells()
    notebook.cells[0].source += (
        "\n\nThe visual evidence section shows forecast/observation overlays, paired errors, "
        "regional stability, and a separate bounded parameter-sensitivity study. "
        "Every figure is also exported as PNG and vector PDF."
    )
    summary_path = Path("reports/regional_classical_benchmark/full/experiment_summary.json")
    if summary_path.exists():
        results = json.loads(summary_path.read_text())
        scores = {row["model"]: row for row in results["overall_metrics"]}
        if results["complete_comparison"]:
            headline = (
                f"Across 2021–2023, regional Ridge scores "
                f"**{scores['regional_ridge_calendar_load']['wape_percent']:.2f}% WAPE**, "
                f"daily SARIMA **{scores['sarima_100_100_24']['wape_percent']:.2f}%**, "
                f"weekly naive **{scores['weekly_naive']['wape_percent']:.2f}%**, and "
                f"ARIMA **{scores['arima_210']['wape_percent']:.2f}%**. "
                f"Each model is evaluated on "
                f"**{int(scores['weekly_naive']['observations']):,} common forecast rows**."
            )
            notebook.cells[0]["source"] += "\n\n" + headline
            notebook.cells[0]["source"] += (
                "\n\nOne SARIMA fit needed a Powell retry after an L-BFGS line-search failure. "
                "All final fits converged. "
                "The original attempt and recovery provenance are retained."
            )
    notebook.metadata.kernelspec = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.12"}
    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"classical-{index:02d}"
    nbf.validate(notebook)
    return notebook


if __name__ == "__main__":
    destination = Path("notebooks/05_classical_model_comparison.ipynb")
    nbf.write(build_notebook(), destination)
    subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", str(destination)], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "format", str(destination)], check=True)
    print(destination)
