"""Export the controlled weather comparison and a short evidence-backed learning readout."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.evaluation.regional import aggregate_metrics
from powercast.evaluation.regional_weather import CONTROL, LABELS, REFERENCE, WEATHER
from powercast.evaluation.visual_evidence import REGIONS, finish
from powercast.visualization import BLUE, INK, ORANGE, set_research_style


def plot(directory):
    summary = json.loads((directory / "experiment_summary.json").read_text())
    assert summary["scope"] == "full_development_regional_weather"
    assert summary["complete_comparison"] and not summary["protected_2024_opened"]
    set_research_style()
    figures = directory / "figures"
    figures.mkdir(exist_ok=True)
    metrics = pd.read_csv(directory / "overall_metrics.csv").set_index("model")
    assert metrics.comparison_complete.all() and metrics.observations.nunique() == 1
    count = int(metrics.observations.iloc[0])
    horizon = pd.read_csv(directory / "metrics_by_horizon.csv").pivot(
        index="horizon_hours", columns="model", values="wape_percent"
    )
    colors = {REFERENCE: INK, CONTROL: BLUE, WEATHER: ORANGE}
    styles = {REFERENCE: ":", CONTROL: "--", WEATHER: "-"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for model in LABELS:
        axes[0].plot(
            horizon.index,
            horizon[model],
            color=colors[model],
            linestyle=styles[model],
            label=LABELS[model],
        )
    axes[0].set_ylabel("WAPE (%) — lower is better")
    axes[0].legend()
    delta = horizon[WEATHER] - horizon[CONTROL]
    axes[1].plot(delta.index, delta, color=BLUE, marker="o", markersize=3)
    axes[1].axhline(0, color=INK, linewidth=1)
    axes[1].set(
        xlabel="Forecast horizon (elapsed hours)",
        ylabel="Weather − control WAPE (pp)",
        xticks=[1, 4, 8, 12, 16, 20, 24],
        xlim=(1, 24),
    )
    finish(
        fig,
        figures,
        "weather_by_horizon",
        "Regional Ridge error by forecast horizon",
        f"12 regions • 2021–2023 • {count:,} common rows • matched-training comparison",
    )
    plt.close(fig)

    regional = pd.read_csv(directory / "metrics_by_region.csv", dtype={"region_code": str}).pivot(
        index="region_code", columns="model", values="wape_percent"
    )
    delta = (regional[WEATHER] - regional[CONTROL]).sort_values()
    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(
        delta.index.map(REGIONS), delta, color=[BLUE if x < 0 else ORANGE for x in delta]
    )
    ax.bar_label(bars, labels=[f"{x:+.4f}" for x in delta], padding=5)
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_xlabel("Weather − matched no-weather WAPE (percentage points)")
    ax.margins(x=0.25)
    finish(
        fig,
        figures,
        "weather_by_region",
        "Regional effect of adding delayed weather",
        "2021–2023 • horizons 1–24 • negative = improvement • identical training/evaluation rows",
    )
    plt.close(fig)

    origin = pd.Timestamp("2023-01-10T00:00:00Z")
    rows = []
    for h in range(1, 25):
        frame = pd.read_parquet(directory / "predictions" / f"validation_2023_h{h:02d}.parquet")
        rows.append(frame.loc[frame.region_code.eq("11") & frame.origin_ts_utc.eq(origin)])
    trajectory = pd.concat(rows).sort_values("horizon_hours")
    assert len(trajectory) == 24 and trajectory.common_eligible.all()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(trajectory.horizon_hours, trajectory.target_load_mw, color=INK, label="Observed")
    for model in LABELS:
        ax.plot(
            trajectory.horizon_hours,
            trajectory[model],
            color=colors[model],
            linestyle=styles[model],
            label=LABELS[model],
        )
    ax.set(
        xlabel="Forecast horizon (elapsed hours)",
        ylabel="Regional demand (MW)",
        xticks=[1, 4, 8, 12, 16, 20, 24],
        xlim=(1, 24),
    )
    ax.legend(ncols=2, fontsize=9)
    finish(
        fig,
        figures,
        "weather_single_origin",
        "Observed demand and regional Ridge forecasts",
        "Île-de-France • issued 10 Jan 2023 00:00 UTC • calendar-selected example, 24 horizons",
    )
    plt.close(fig)

    weekly = pd.read_csv(directory / "weekly_metrics.csv", parse_dates=["week_start"])
    start = pd.to_datetime(weekly.fold.str.removeprefix("validation_") + "-01-01", utc=True)
    end = start + pd.offsets.YearBegin(1)
    weekly = weekly.loc[
        weekly.week_start.ge(start) & (weekly.week_start + pd.Timedelta(days=7)).le(end)
    ]
    week_scores = weekly.pivot(index=["fold", "week_start"], columns="model", values="wape_percent")
    years = pd.read_csv(directory / "metrics_by_fold.csv").pivot(
        index="fold", columns="model", values="wape_percent"
    )
    change = float(metrics.loc[WEATHER, "wape_percent"] - metrics.loc[CONTROL, "wape_percent"])
    relative = 100 * change / metrics.loc[CONTROL, "wape_percent"]
    regions_better = int(regional[WEATHER].lt(regional[CONTROL]).sum())
    years_better = int(years[WEATHER].lt(years[CONTROL]).sum())
    weeks_better = int(week_scores[WEATHER].lt(week_scores[CONTROL]).sum())
    reference_change = metrics.loc[CONTROL, "wape_percent"] - metrics.loc[REFERENCE, "wape_percent"]
    table = ["| Candidate | WAPE (%) | MAE (MW) | RMSE (MW) |", "| --- | ---: | ---: | ---: |"]
    for model, row in metrics.sort_values("wape_percent").iterrows():
        table.append(
            f"| {LABELS[model]} | {row.wape_percent:.4f} | {row.mae_mw:.2f} | {row.rmse_mw:.2f} |"
        )
    text = f"""# Regional Ridge: does delayed weather help?

Weather minus matched no-weather WAPE is **{change:+.4f} percentage points**
({relative:+.2f}% relative). Negative means lower error after adding weather.
The comparison uses {count:,} common forecast rows across 12 regions, 2021–2023,
and horizons 1–24, with alpha 100 and identical training rows.

{chr(10).join(table)}

Weather has lower WAPE in **{regions_better}/12 regional summaries**, **{years_better}/3 yearly
summaries**, and **{weeks_better}/{len(week_scores)} complete UTC weeks**. These descriptive
checks do not establish statistical significance or improvement at every individual origin.

## What this experiment teaches

The no-weather control differs from the existing Ridge reference by {reference_change:+.4f}
WAPE percentage points because the controlled pair restricts training to rows where weather
is also available. Compare weather against that control to isolate the added inputs.

Weather means the existing five temperature features, delayed by 48 hours, with one station
per region. This result does not evaluate issued weather forecasts, population predictors,
different weather transformations, or retuned hyperparameters. No new external download was
needed. The packaged baseline is unchanged; model promotion is a separate decision.

## Plots

- [Horizon comparison](figures/weather_by_horizon.png): where the effect occurs.
- [Regional comparison](figures/weather_by_region.png): whether the effect is broad.
- [Forecast example](figures/weather_single_origin.png): compare observed and predicted demand.

PDF companions are in the same figures directory. The example origin was fixed by calendar
before reviewing errors. All results are development evidence; no final 2024 targets were used.
"""
    (directory / "findings.md").write_text(text)
    # Reconcile plot inputs with aggregate components before marking the readout complete.
    components = pd.read_csv(directory / "metric_components.csv")
    recomputed = aggregate_metrics(components, ["model"]).set_index("model")
    np.testing.assert_allclose(
        recomputed.wape_percent, metrics.loc[recomputed.index, "wape_percent"]
    )
    write_json_atomic(
        {
            "status": "passed",
            "rows_per_model": count,
            "weather_minus_control_wape_pp": change,
            "regions_better": regions_better,
            "years_better": years_better,
            "weeks_better": weeks_better,
            "complete_weeks": len(week_scores),
            "summary_sha256": sha256_file(directory / "experiment_summary.json"),
            "plot_script_sha256": sha256_file(Path(__file__)),
            "figures_sha256": {p.name: sha256_file(p) for p in sorted(figures.iterdir())},
        },
        directory / "visual_validation.json",
    )
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("reports/regional_weather_comparison")
    )
    plot(parser.parse_args().directory)
