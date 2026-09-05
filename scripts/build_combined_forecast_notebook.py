"""Build the visual companion to the full improved-SARIMA/combined experiment."""

import subprocess
import sys
from pathlib import Path

import nbformat as nbf


def build_notebook():
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        md("""# Improved SARIMA and combined regional forecasts

## tl;dr

Can improved daily dynamics or a fixed SARIMA/Ridge switching rule improve the regional
Ridge reference? This notebook scores the same 12 regions, 2021–2023 validation years,
and all 24 horizons as notebook 05. Headline results below come from the executed run.

**Development evidence:** the SARIMA order and switching point were chosen using earlier
development results. This is an expanded comparison, not independent confirmation or a
2024 test. No production model is replaced automatically."""),
        code("""import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / "pyproject.toml").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.evaluation.combined import (
    HYBRID_IMPROVED, HYBRID_ORIGINAL, IMPROVED, LABELS, ORIGINAL, RIDGE, fixed_switch,
)
from powercast.evaluation.regional import SUM_COLUMNS, aggregate_metrics
from powercast.evaluation.visual_evidence import REGIONS, annotated_heatmap, finish
from powercast.visualization import BLUE, GOLD, INK, ORANGE, set_research_style

set_research_style()
RESULTS = ROOT / "reports/regional_combined_forecast"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(exist_ok=True)
summary = json.loads((RESULTS / "experiment_summary.json").read_text())
assert summary["scope"] == "full_development_combined"
assert not summary["protected_2024_opened"]
assert summary["complete_comparison"], "Inspect missing forecasts before ranking candidates"
metrics = pd.read_csv(RESULTS / "overall_metrics.csv").set_index("model")
assert metrics.comparison_complete.all()
ordered = metrics.sort_values("wape_percent")
display(ordered[["wape_percent", "mae_mw", "rmse_mw", "bias_mw", "forecast_coverage"]].round(4))
best = ordered.iloc[0]
print(f"Lowest full-development WAPE: {LABELS[ordered.index[0]]}, {best.wape_percent:.4f}%")
for model in [IMPROVED, HYBRID_ORIGINAL, HYBRID_IMPROVED]:
    difference = metrics.loc[model, "wape_percent"] - metrics.loc[RIDGE, "wape_percent"]
    print(f"{LABELS[model]} minus regional Ridge: {difference:+.4f} WAPE percentage points")"""),
        md("""## Context & Methods

### Key Assumptions

- Original SARIMA: `(1,0,0)(1,0,0,24)`, constant. Improved SARIMA:
  `(2,0,0)(1,0,0,24)`, constant. Both use regional load history only.
- Regional Ridge retains alpha 100 and its existing calendar/load features.
- Both combined candidates use their SARIMA at horizons **1–4** and regional Ridge at
  **5–24**. The rule is based only on horizon; it does not observe the future target.
- No switching-point search, weight tuning, or automatic promotion is performed here.
- All preprocessing/parameters use the corrected fitting cutoff. At origin `o`, the
  latest usable load is labelled `o−1h`. Classical states update causally with fixed parameters.
- Expanding training begins in 2017; validation covers complete years 2021, 2022, 2023.
  Missing observations retain their UTC grid positions and are never imputed.
- All candidates retain the original common-eligibility denominator. Failed fits stay
  missing and invalidate a complete comparison; they never trigger a fallback to Ridge.

Nine improved-SARIMA fits are reused from the bounded study after verifying source/code
checksums and identical training windows. Their reconstructed predictions must match the
saved four-horizon predictions within **0.001 MW**, allowing for JSON coefficient rounding.
The other 27 region/year fits are new. This expands to all horizons and regions without
refitting identical models unnecessarily. Daily seasonality remains 24 elapsed UTC hours.

The next structural experiment—calendar and multiple-seasonal regression with ARIMA errors—
is outside this milestone. Here we test the concrete order and switching rule supported by
notebook 05 before adding another model family."""),
        md("""## Data

### 1. Verify scope, fitted parameters, and artifact provenance

The original six forecast columns are reused unchanged. New forecasts and report outputs
live in `reports/regional_combined_forecast/`. The fitting runner checkpoints each completed
region/year so an interrupted run can resume without losing completed fits."""),
        code("""for path, expected in summary["source_sha256"].items():
    assert sha256_file(ROOT / path) == expected, f"Changed source: {path}"
assert len(summary["regions"]) == 12 and len(summary["folds"]) == 3
assert len(list((RESULTS / "predictions").glob("*.parquet"))) == 72
audit = pd.read_json(RESULTS / "fit_audit.json")
assert len(audit) == 36 and audit.converged.all()
assert (pd.to_datetime(audit.latest_fit_label_available_ts_utc, utc=True)
        <= pd.to_datetime(audit.fit_origin_ts_utc, utc=True)).all()
display(audit.groupby(["fold", "fit_reused"]).size().rename("Region fits").unstack(fill_value=0))
reused = audit.loc[audit.fit_reused]
print("Largest reconstruction difference:", reused.reuse_max_prediction_difference_mw.max(), "MW")
display(metrics[["expected", "observations", "forecast_coverage"]])"""),
        md("""## Results

### 2. Overall forecast error

WAPE is total absolute regional forecast error divided by total actual regional demand.
It pools the same eligible forecast rows across all horizons; it is not national-series WAPE.
The lower panel shows the smaller differences from regional Ridge on a separate, labelled
scale. Negative means improvement."""),
        code("""fig, axes = plt.subplots(2, 1, figsize=(12, 8))
ranking = metrics.sort_values("wape_percent", ascending=False)
bars = axes[0].barh(ranking.index.map(LABELS), ranking.wape_percent, color=BLUE)
axes[0].bar_label(bars, fmt="%.4f", padding=5)
axes[0].set(xlabel="WAPE (%) — lower is better", xlim=(0, ranking.wape_percent.max() * 1.15))
differences = ranking.wape_percent - metrics.loc[RIDGE, "wape_percent"]
axes[1].scatter(differences, differences.index.map(LABELS), color=BLUE, s=55)
axes[1].axvline(0, color=INK, linewidth=1)
axes[1].set_xlabel("WAPE − regional Ridge (percentage points)")
for model, value in differences.items():
    axes[1].annotate(f"{value:+.4f}", (value, LABELS[model]),
                     xytext=(8, 5), textcoords="offset points", fontsize=9)
axes[1].margins(x=0.2, y=0.2)
finish(fig, FIGURES, "overall_comparison", "Full-development comparison",
       "12 regions • 2021–2023 • horizons 1–24 • fixed switching rule after horizon 4")
plt.show()"""),
        md("""### 3. Where does the improvement occur?

The combined forecast equals SARIMA through hour 4 and equals regional Ridge afterward.
Consequently, **all improvement over Ridge comes from horizons 1–4**. Equal curves beyond
hour 4 are expected, not missing lines. The lower panel isolates the two combined models
and their improvement relative to Ridge."""),
        code("""by_horizon = pd.read_csv(RESULTS / "metrics_by_horizon.csv")
horizon_scores = by_horizon.pivot(index="horizon_hours", columns="model", values="wape_percent")
COLOURS = {RIDGE: INK, ORIGINAL: "#8DB7D5", IMPROVED: BLUE,
           HYBRID_ORIGINAL: GOLD, HYBRID_IMPROVED: ORANGE}
STYLES = {RIDGE: "-", ORIGINAL: ":", IMPROVED: "--",
          HYBRID_ORIGINAL: "-.", HYBRID_IMPROVED: (0, (5, 2))}
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for model in LABELS:
    axes[0].plot(horizon_scores.index, horizon_scores[model], color=COLOURS[model],
                 linestyle=STYLES[model], label=LABELS[model])
for model in [HYBRID_ORIGINAL, HYBRID_IMPROVED]:
    axes[1].plot(horizon_scores.index, horizon_scores[model] - horizon_scores[RIDGE],
                 color=COLOURS[model], linestyle=STYLES[model], label=LABELS[model])
for ax in axes:
    ax.axvline(4.5, color=INK, linestyle=":", linewidth=1)
axes[0].set_ylabel("WAPE (%)")
axes[0].legend(ncols=2)
axes[1].axhline(0, color=INK, linewidth=1)
axes[1].set(xlabel="Forecast horizon (elapsed hours)", ylabel="WAPE − regional Ridge (pp)",
            xlim=(1, 24), xticks=[1, 4, 5, 8, 12, 16, 20, 24])
axes[1].legend()
finish(fig, FIGURES, "horizon_comparison", "Forecast error by horizon",
       "12 regions • 2021–2023 • dotted vertical line separates the two components")
plt.show()"""),
        md("""### 4. Does the result hold across regions and validation years?

The heatmap shows WAPE differences from regional Ridge, with zero as the neutral reference.
The yearly dots are observed validation outcomes, not confidence intervals. Each dimension
aggregates over all other forecast rows, so neither view proves improvement in every
region/year combination."""),
        code("""by_region = pd.read_csv(
    RESULTS / "metrics_by_region.csv", dtype={"region_code": str}
)
regional = by_region.pivot(index="region_code", columns="model", values="wape_percent")
challengers = [ORIGINAL, IMPROVED, HYBRID_ORIGINAL, HYBRID_IMPROVED]
delta = regional[challengers].sub(regional[RIDGE], axis=0).rename(index=REGIONS, columns=LABELS)
fig, ax = plt.subplots(figsize=(12, 8))
image = annotated_heatmap(ax, delta, signed=True, fmt=".3f")
fig.colorbar(image, ax=ax, label="WAPE − regional Ridge (percentage points)")
finish(fig, FIGURES, "regional_comparison", "Regional error differences",
       "2021–2023 • horizons 1–24 • blue/negative = improvement; orange/positive = worse")
plt.show()
by_fold = pd.read_csv(RESULTS / "metrics_by_fold.csv")
yearly = by_fold.pivot(index="model", columns="fold", values="wape_percent").reindex(LABELS)
fig, ax = plt.subplots(figsize=(11, 5))
for fold, marker, color in zip(yearly.columns, ["o", "s", "^"], [BLUE, GOLD, INK], strict=True):
    ax.scatter(yearly[fold], np.arange(len(yearly)), marker=marker, color=color,
               label=fold.removeprefix("validation_"), s=65)
ax.set(yticks=range(len(yearly)), yticklabels=yearly.index.map(LABELS), xlabel="WAPE (%)")
ax.legend(title="Validation year", ncols=3)
finish(fig, FIGURES, "yearly_comparison", "Validation-year stability",
       "12 regions • horizons 1–24 • individual annual outcomes, not uncertainty intervals")
plt.show()"""),
        md("""### 5. How consistent are the weekly differences?

Weekly WAPE pools numerators and denominators over all 24 horizons. The same common
forecast rows contribute to each candidate. Only complete Monday–Sunday UTC calendar
weeks within a validation year are plotted; missing observations follow common eligibility.
The boxes show the middle 50% and median; whiskers extend to observations within 1.5 IQR.
Separate panels use different scales. These distributions describe consistency, not
statistical significance: weeks and regional errors can remain dependent."""),
        code("""weekly_parts = pd.read_csv(
    RESULTS / "weekly_metrics.csv", parse_dates=["week_start"]
)
weekly_all = aggregate_metrics(weekly_parts, ["model", "fold", "week_start"])
start = pd.to_datetime(weekly_all.fold.str.removeprefix("validation_") + "-01-01", utc=True)
end = start + pd.offsets.YearBegin(1)
complete_weeks = weekly_all.week_start.ge(start) & (
    weekly_all.week_start + pd.Timedelta(days=7)
).le(end)
weekly_complete = weekly_all.loc[complete_weeks]
week_scores = weekly_complete.pivot(
    index=["fold", "week_start"], columns="model", values="wape_percent"
)
week_counts = weekly_complete.pivot(
    index=["fold", "week_start"], columns="model", values="observations"
)
assert week_counts.nunique(axis=1).eq(1).all() and week_scores.notna().all().all()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
pair_records = []
for ax, names in zip(axes, [[ORIGINAL, IMPROVED], [HYBRID_ORIGINAL, HYBRID_IMPROVED]], strict=True):
    differences = [week_scores[model] - week_scores[RIDGE] for model in names]
    ax.boxplot(differences, tick_labels=[LABELS[m] for m in names],
               medianprops={"color": BLUE}, flierprops={"marker": ".", "alpha": 0.4})
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_ylabel("Weekly WAPE − regional Ridge (pp)")
    ax.tick_params(axis="x", labelrotation=15)
    for model, difference in zip(names, differences, strict=True):
        pair_records.append({"model": model, "weeks": len(difference),
            "median_difference_pp": difference.median(),
            "fraction_weeks_better_than_ridge": difference.lt(0).mean()})
paired = pd.DataFrame(pair_records)
paired.to_csv(RESULTS / "paired_weekly_summary.csv", index=False)
finish(fig, FIGURES, "paired_weekly_comparison", "Weekly error differences from regional Ridge",
       "12 regions • complete UTC weeks in 2021–2023 • horizons 1–24 • panel scales differ")
plt.show()
display(paired.round(4))"""),
        md("""### 6. What does the combined forecast actually look like?

The origin below is fixed by calendar, not by model performance, and matches notebook 05's
example. Every forecast point in a panel was issued at the same time. The orange vertical
line marks the handover between horizons 4 and 5. A switching rule can introduce a jump;
the observed trajectory provides context for judging it. One example is not a general
continuity guarantee.

Change `REGION`, `FOLD`, and `ORIGIN` together to inspect another development origin."""),
        code("""REGION, FOLD, ORIGIN = "11", "validation_2023", pd.Timestamp("2023-01-10T00:00:00Z")
origin_rows = []
for horizon in range(1, 25):
    frame = pd.read_parquet(RESULTS / "predictions" / f"{FOLD}_h{horizon:02d}.parquet")
    origin_rows.append(frame.loc[frame.region_code.eq(REGION) & frame.origin_ts_utc.eq(ORIGIN)])
trajectory = pd.concat(origin_rows).sort_values("horizon_hours")
assert len(trajectory) == 24 and trajectory.common_eligible.all()
fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True, sharey=True)
for ax, model in zip(axes.flat, LABELS, strict=False):
    ax.plot(trajectory.horizon_hours, trajectory.target_load_mw, color=INK, label="Observed")
    ax.plot(trajectory.horizon_hours, trajectory[model],
            color=BLUE, linestyle="--", label="Forecast")
    ax.axvline(4.5, color=ORANGE, linestyle=":", linewidth=1)
    ax.set(title=LABELS[model], xlabel="Horizon after issuance (hours)", ylabel="Demand (MW)",
           xticks=[1, 4, 5, 12, 18, 24], xlim=(1, 24))
axes[0, 0].legend()
axes[-1, -1].axis("off")
axes[-1, -1].text(0.05, 0.5,
    "Combined forecast:\\n\\n1–4h: SARIMA\\n5–24h: regional Ridge\\n\\n"
    "The switch is fixed before scoring.",
    transform=axes[-1, -1].transAxes, fontsize=12, va="center")
finish(fig, FIGURES, "single_origin_comparison", "Observed demand and issued forecast trajectories",
       f"{REGIONS[REGION]} • origin {ORIGIN:%d %b %Y %H:%M UTC} • all 24 common horizons")
plt.show()"""),
        md("""### 7. Check the hour-4 to hour-5 transition across all origins

For matched origins, compare the forecast change `prediction(h5) − prediction(h4)` with
the observed change `actual(h5) − actual(h4)`. The plotted MAE measures errors in that
one-hour change. This is a diagnostic guardrail alongside level-forecast accuracy; it is
not another selection criterion fitted to the best-looking example."""),
        code("""transition_sums = {model: 0.0 for model in LABELS}
transition_count = 0
for fold in summary["folds"]:
    fourth = pd.read_parquet(RESULTS / "predictions" / f"{fold['name']}_h04.parquet")
    fifth = pd.read_parquet(RESULTS / "predictions" / f"{fold['name']}_h05.parquet")
    matched = fourth.merge(fifth, on=["region_code", "origin_ts_utc"],
                           suffixes=("_h4", "_h5"), validate="one_to_one")
    matched = matched.loc[matched.common_eligible_h4 & matched.common_eligible_h5]
    assert (matched.target_ts_utc_h5 - matched.target_ts_utc_h4).eq(pd.Timedelta(hours=1)).all()
    actual_change = matched.target_load_mw_h5 - matched.target_load_mw_h4
    transition_count += len(matched)
    for model in LABELS:
        predicted_change = matched[f"{model}_h5"] - matched[f"{model}_h4"]
        transition_sums[model] += (predicted_change - actual_change).abs().sum()
transition = pd.DataFrame({"model": list(LABELS),
    "change_mae_mw": [transition_sums[m] / transition_count for m in LABELS],
    "matched_origin_count": transition_count})
transition.to_csv(RESULTS / "transition_metrics.csv", index=False)
fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.barh(transition.model.map(LABELS), transition.change_mae_mw, color=BLUE)
ax.bar_label(bars, fmt="%.1f", padding=5)
ax.set(xlabel="MAE of predicted hour-4 to hour-5 demand change (MW)",
       xlim=(0, transition.change_mae_mw.max() * 1.2))
finish(fig, FIGURES, "switch_transition",
       "Accuracy of the forecast change at the switching boundary",
       f"12 regions • 2021–2023 • {transition_count:,} paired common origins • lower is better")
plt.show()"""),
        md("""## Takeaways

Read overall improvement together with horizon coverage, regional/yearly stability, weekly
consistency, and transition behaviour. The rule can improve average demand-level accuracy
while making the forecast trajectory less smooth. Any decision to change the rule must be
documented as another development experiment.

In the completed full-development run, the original SARIMA/Ridge combination has the lowest
WAPE. The revised SARIMA improves standalone average WAPE but is worse than the original
at each of horizons 1–4, so it is a weaker short-horizon component for this fixed rule.
The original combination beats Ridge in 12/12 regional and 3/3 yearly summaries and in
79.2% of 154 complete weeks. These are descriptive development results.

The advantage also depends on the metric: Ridge has slightly lower overall RMSE. Both
combined models have substantially larger h4-to-h5 change errors than Ridge. Keep Ridge
as the reference while evaluating whether the WAPE benefit warrants that transition cost.
A smooth handover would require a separately documented development experiment.

The results below describe this expanded comparison only. They do not establish optimized
family performance or justify opening the final 2024 evaluation before the model is frozen."""),
        code("""for model in [HYBRID_ORIGINAL, HYBRID_IMPROVED]:
    improvement = metrics.loc[RIDGE, "wape_percent"] - metrics.loc[model, "wape_percent"]
    relative = 100 * improvement / metrics.loc[RIDGE, "wape_percent"]
    regions_better = int(regional[model].lt(regional[RIDGE]).sum())
    years_better = int(yearly.loc[model].lt(yearly.loc[RIDGE]).sum())
    print(f"{LABELS[model]}: {improvement:.4f} WAPE pp reduction ({relative:.2f}% relative); "
          f"better in {regions_better}/12 regional and {years_better}/3 yearly summaries.")
transition_index = transition.set_index("model")
for model in [HYBRID_ORIGINAL, HYBRID_IMPROVED]:
    change_error = transition_index.loc[model, "change_mae_mw"]
    ridge_change_error = transition_index.loc[RIDGE, "change_mae_mw"]
    print(f"{LABELS[model]}: h4-to-h5 change MAE {change_error:.1f} MW "
          f"versus Ridge {ridge_change_error:.1f} MW "
          f"({change_error / ridge_change_error:.2f} times Ridge).")
print(f"Lowest overall RMSE: {LABELS[metrics.rmse_mw.idxmin()]}, "
      f"{metrics.rmse_mw.min():.2f} MW")
print("Evaluate the switching-boundary tradeoff before choosing a combined model.")
print("No automatic model promotion. No 2024 targets used.")
write_json_atomic({"notebook_checks": "passed", "figures": len(list(FIGURES.glob("*.png"))),
    "matched_transition_origins": transition_count,
    "source_summary_sha256": sha256_file(RESULTS / "experiment_summary.json"),
    "paired_week_count": int(paired.weeks.iloc[0]),
    "selection_scope": "development only"}, RESULTS / "notebook_validation.json")"""),
    ]
    notebook.metadata.kernelspec = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata.language_info = {"name": "python", "version": "3.12"}
    for index, cell in enumerate(notebook.cells):
        cell.id = f"combined-{index:02d}"
    nbf.validate(notebook)
    return notebook


if __name__ == "__main__":
    path = Path("notebooks/06_improved_sarima_and_combined_forecasts.ipynb")
    nbf.write(build_notebook(), path)
    subprocess.run([sys.executable, "-m", "ruff", "check", "--fix", str(path)], check=True)
    subprocess.run([sys.executable, "-m", "ruff", "format", str(path)], check=True)
    print(path)
