"""Generate the external, non-training 2026 extreme-heat case-study notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "03_2026_heatwave_case_study.ipynb"


def markdown(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip())


def build_notebook() -> nbf.NotebookNode:
    cells = [
        markdown(
            """
# 2026 extreme-heat case study — external to the core benchmark

## tl;dr

- This notebook is an external descriptive stress case. It does not alter the 2017–2023
  development evidence, the untouched 2024 benchmark, or any feature/model decision.
- The frozen snapshot covers 2,880 complete UTC hours from 1 May through 28 August 2026.
  RTE target status changes transparently from consolidated to real-time at the July boundary;
  the eight-station national weather series is complete.
- Relative to 2017–2023 summer weather, 2026 spends substantially more time in the upper
  temperature tail: about 16% of hours exceed the historical 95th percentile and 6% exceed
  the historical 99th percentile.
- Three 2026 hours exceed the eight-station historical maximum. Most of the case study remains
  within historical support, but the extreme tail is much more densely occupied.
- Realized weather is used ex post to answer *what happened*. Operational forecasting must
  later use only weather available at the forecast origin.
"""
        ),
        markdown(
            """
## Context & methods

### Scientific separation

```text
CORE STUDY                  EXTERNAL CASE STUDY
2017–2023 development       May–August 2026 descriptive snapshot
2024 final benchmark        no feature/model feedback
```

The historical reference is always 2017–2023. No 2024 temperature-demand curve, lag
diagnostic, event selection, or intermediate comparison is computed.

### Official event evidence

Météo-France identifies three national 2026 heatwaves: 17–30 June, 4–19 July, and
28 July–19 August. These intervals come from the official Météo-France heatwave review:
<https://education.meteofrance.fr/changement-climatique/changement-climatique-quel-impact-sur-les-vagues-de-chaleur>.

For symmetric comparisons with historical summers, the notebook also defines
*project-extreme days* using the 99th percentile of 2017–2023 summer daily mean national
temperature. Official event dates and project-defined thresholds are kept distinct.
"""
        ),
        code(
            """
import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / "artifacts").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from powercast.visualization import (
    INK,
    NEUTRAL,
    ORANGE,
    PURPLE,
    format_mw_axis,
    save_figure,
    set_research_style,
)

set_research_style()
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 150)
FIGURE_DIRECTORY = ROOT / "reports" / "figures"
DEVELOPMENT_START = pd.Timestamp("2017-01-01T00:00:00Z")
DEVELOPMENT_END = pd.Timestamp("2024-01-01T00:00:00Z")
"""
        ),
        markdown("## Data\n\n### 1. Load the separated snapshots and assert period roles"),
        code(
            """
historical_load = pd.read_parquet(ROOT / "artifacts/rte/load_hourly.parquet")
historical_weather = pd.read_parquet(ROOT / "artifacts/meteo/weather_fr_hourly.parquet")
case = pd.read_parquet(ROOT / "artifacts/case_study_2026/case_study_hourly.parquet")
case_station_weather = pd.read_parquet(
    ROOT / "artifacts/case_study_2026/weather_station_hourly.parquet"
)
with (ROOT / "reports/case_study_2026_data_quality.json").open(encoding="utf-8") as stream:
    case_quality = json.load(stream)
with (ROOT / "configs/case_study_2026.yaml").open(encoding="utf-8") as stream:
    case_config = yaml.safe_load(stream)

historical = historical_load.merge(
    historical_weather[["ts_utc", "temperature_c"]],
    on="ts_utc",
    validate="one_to_one",
)
historical = historical.loc[
    historical["ts_utc"].ge(DEVELOPMENT_START)
    & historical["ts_utc"].lt(DEVELOPMENT_END)
].copy()

assert historical["ts_utc"].dt.year.max() == 2023
assert historical["ts_utc"].lt(DEVELOPMENT_END).all()
assert case["ts_utc"].dt.year.eq(2026).all()
assert case_quality["separation"]["core_benchmark_modified"] is False

for frame in [historical, case]:
    frame["ts_paris"] = frame["ts_utc"].dt.tz_convert("Europe/Paris")
    frame["date_local"] = frame["ts_paris"].dt.date
    frame["local_hour"] = frame["ts_paris"].dt.hour
    frame["month"] = frame["ts_paris"].dt.month

case_day_counts = case.groupby("date_local").size()
complete_case_dates = set(case_day_counts.loc[case_day_counts.eq(24)].index)
case["complete_local_day"] = case["date_local"].isin(complete_case_dates)

historical_summer = historical.loc[historical["month"].isin([6, 7, 8])].copy()
case_summer = case.loc[
    case["month"].isin([6, 7, 8]) & case["complete_local_day"]
].copy()

print(f"Historical summer hours (2017–2023): {len(historical_summer):,}")
print(f"Complete 2026 summer hours: {len(case_summer):,}")
print(f"2026 UTC range: {case['ts_utc'].min()} to {case['ts_utc'].max()}")
"""
        ),
        markdown(
            """
### 2. Case-study quality and provenance

**Question.** Are electricity and weather sufficiently complete and traceable before any
extreme-heat comparison?

RTE’s real-time table is rolling: May–June observations have already moved to the consolidated
dataset, while July–August remain real-time in this snapshot. The two official sources are
joined without overlap, and their status remains attached to every hourly target.
"""
        ),
        code(
            """
period_quality = pd.Series(case_quality["period"], name="timestamp")
display(period_quality.to_frame())

quality_summary = pd.Series(
    {
        "hourly rows": len(case),
        "missing hourly load": int(case["load_mw"].isna().sum()),
        "missing national temperature": int(case["temperature_c"].isna().sum()),
        "duplicate UTC timestamps": int(case["ts_utc"].duplicated().sum()),
        "minimum contributing stations": int(case["station_count"].min()),
        "station-level missing temperatures": int(
            case_station_weather["temperature_c"].isna().sum()
        ),
    },
    name="value",
)
display(quality_summary.to_frame())
display(
    case["source_status"]
    .value_counts()
    .rename_axis("RTE source status")
    .to_frame("hourly targets")
)

provenance = pd.DataFrame(
    [
        {
            "source": name,
            "dataset": details["dataset_id"],
            "status": details["source_status"],
            "sha256": details["sha256"],
        }
        for name, details in case_quality["rte"]["sources"].items()
    ]
)
display(provenance)
print("Weather resource checksums:", len(case_quality["weather"]["raw_resources"]))
"""
        ),
        markdown(
            """
The requested end is `2026-08-29 00:00 UTC`, deliberately excluding the still-partial current
UTC day. Both sources contain newer partial observations, reported above, but the common
analysis ends after the fully closed day of 28 August. There is no load or national-weather
missingness within the 2,880-hour case-study grid, and all eight stations contribute at every
hour.
"""
        ),
        markdown(
            """
## Results

### Question 1 — How extreme were 2026 summer temperatures?

**Why do we care?** A model trained on ordinary historical support can behave differently when
the covariate distribution concentrates in a thin or unseen tail.
"""
        ),
        code(
            """
hourly_percentiles = historical_summer["temperature_c"].quantile([0.95, 0.975, 0.99])
threshold_summary = pd.DataFrame(
    {
        "historical threshold °C": hourly_percentiles.to_numpy(),
        "historical exceedance %": [
            100 * (historical_summer["temperature_c"] > value).mean()
            for value in hourly_percentiles
        ],
        "2026 exceedance %": [
            100 * (case_summer["temperature_c"] > value).mean()
            for value in hourly_percentiles
        ],
    },
    index=["95th", "97.5th", "99th"],
)
display(threshold_summary.round(2))

historical_maximum = historical_summer["temperature_c"].max()
case_maximum = case_summer["temperature_c"].max()
outside_support = case_summer["temperature_c"].gt(historical_maximum)
print(f"Historical maximum: {historical_maximum:.1f} °C")
print(f"2026 maximum: {case_maximum:.1f} °C")
print(
    f"2026 hours above the historical maximum: {outside_support.sum()} "
    f"({100 * outside_support.mean():.2f}%)"
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
temperature_bins = np.arange(-8, 40.5, 1.0)
axes[0].hist(
    historical_summer["temperature_c"],
    bins=temperature_bins,
    density=True,
    color=NEUTRAL,
    alpha=0.45,
    label="2017–2023 summer",
)
axes[0].hist(
    case_summer["temperature_c"],
    bins=temperature_bins,
    density=True,
    histtype="step",
    linewidth=2.2,
    color=ORANGE,
    label="2026 summer",
)
axes[0].axvline(hourly_percentiles.loc[0.99], color=INK, linestyle="--", label="Historical 99th percentile")
axes[0].set_title("Summer national-temperature distributions")
axes[0].set_xlabel("Eight-station median temperature (°C)")
axes[0].set_ylabel("Density")
axes[0].legend()

x = np.arange(len(threshold_summary))
width = 0.36
axes[1].bar(
    x - width / 2,
    threshold_summary["historical exceedance %"],
    width,
    color=NEUTRAL,
    label="2017–2023",
)
axes[1].bar(
    x + width / 2,
    threshold_summary["2026 exceedance %"],
    width,
    color=ORANGE,
    label="2026",
)
axes[1].set_title("Hours above historical summer thresholds")
axes[1].set_xticks(x, threshold_summary.index)
axes[1].set_ylabel("Share of summer hours (%)")
axes[1].grid(axis="x", visible=False)
axes[1].legend()
save_figure(fig, "case_2026_temperature_distribution.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)
"""
        ),
        markdown(
            """
**Observation.** The 2026 distribution is shifted strongly toward the historical upper tail.
About 16% of its summer hours exceed the 2017–2023 95th-percentile threshold, 11% exceed the
97.5th, and 6% exceed the 99th. Three hours are slightly above the historical maximum.

**Stress-test implication.** A frozen historical model would frequently operate in sparse
high-temperature support and would marginally extrapolate for three observations.

**Caveat.** The eight-station median is a project weather summary, not Météo-France’s official
30-station national thermal indicator.
"""
        ),
        markdown(
            """
### Question 2 — Did the historical temperature-demand relationship extend into 2026?

**Why do we care?** An overlay can reveal whether the contemporary event occupies unsupported
temperature bins or shows a visibly different descriptive relationship. The historical curve
is computed first and is not refit with 2026.
"""
        ),
        code(
            """
edges = np.arange(
    np.floor(min(historical_summer["temperature_c"].min(), case_summer["temperature_c"].min()) / 2) * 2,
    np.ceil(max(historical_summer["temperature_c"].max(), case_summer["temperature_c"].max()) / 2) * 2 + 2,
    2,
)
historical_summer["temperature_bin"] = pd.cut(
    historical_summer["temperature_c"], bins=edges, right=False
)
case_summer["temperature_bin"] = pd.cut(case_summer["temperature_c"], bins=edges, right=False)

historical_curve = (
    historical_summer.groupby("temperature_bin", observed=True)
    .agg(observations=("load_mw", "count"), temperature_c=("temperature_c", "mean"), load_mw=("load_mw", "mean"))
    .query("observations >= 50")
)
case_curve = (
    case_summer.groupby("temperature_bin", observed=True)
    .agg(observations=("load_mw", "count"), temperature_c=("temperature_c", "mean"), load_mw=("load_mw", "mean"))
    .query("observations >= 10")
)

fig, ax = plt.subplots(figsize=(10.5, 6.0))
ax.plot(
    historical_curve["temperature_c"],
    historical_curve["load_mw"],
    color=NEUTRAL,
    marker="o",
    linestyle="--",
    label="2017–2023 binned mean",
)
ax.plot(
    case_curve["temperature_c"],
    case_curve["load_mw"],
    color=ORANGE,
    marker="o",
    label="2026 binned mean",
)
ax.axvline(historical_maximum, color=INK, linewidth=1.1, linestyle=":", label="Historical maximum")
ax.set_title("Summer temperature–demand relationship")
ax.set_xlabel("Eight-station median temperature (°C)")
ax.set_ylabel("Mean electricity demand (MW)")
format_mw_axis(ax.yaxis)
ax.grid(axis="x", visible=False)
ax.legend()
save_figure(fig, "case_2026_temperature_demand.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)

display(historical_curve.tail(4).round(1))
display(case_curve.tail(4).round(1))
"""
        ),
        markdown(
            """
**Observation.** Within overlapping 2 °C bins, the high-temperature 2026 means broadly extend
the historical upward branch. The 36–38 °C mean is approximately 54.9 GW in both periods, but
2026 supplies twice as many observations in that bin despite representing only one summer.

**Stress-test implication.** The main challenge is dense occupation of historically sparse
support, plus three slightly out-of-support hours—not evidence that a model succeeds there.

**Caveat.** Binned unconditional means mix hour, weekday, holidays, long-run load level, and
source status. This is descriptive, not a fitted response function.
"""
        ),
        markdown(
            """
### Question 3 — How did demand behave on the hottest 2026 days?

**Why do we care?** Daily profiles show whether the upper-tail period coincides with visibly
different afternoon, evening, or overnight demand patterns.
"""
        ),
        code(
            """
historical_daily = historical_summer.groupby("date_local").agg(
    temperature_c=("temperature_c", "mean"), load_mw=("load_mw", "mean")
)
case_daily = case_summer.groupby("date_local").agg(
    temperature_c=("temperature_c", "mean"), load_mw=("load_mw", "mean")
)
daily_extreme_threshold = historical_daily["temperature_c"].quantile(0.99)
historical_extreme_dates = set(
    historical_daily.index[historical_daily["temperature_c"].gt(daily_extreme_threshold)]
)
case_extreme_dates = set(
    case_daily.index[case_daily["temperature_c"].gt(daily_extreme_threshold)]
)
case_summer["project_extreme_day"] = case_summer["date_local"].isin(case_extreme_dates)
historical_summer["project_extreme_day"] = historical_summer["date_local"].isin(
    historical_extreme_dates
)

hottest_days = case_daily.nlargest(4, "temperature_c")
ordinary_2026_profile = case_summer.loc[~case_summer["project_extreme_day"]].groupby(
    "local_hour"
)["load_mw"].mean()
display(hottest_days.round(1))
print(f"Historical daily 99th-percentile threshold: {daily_extreme_threshold:.2f} °C")
print(f"2026 project-extreme days: {len(case_extreme_dates)}")

fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), sharex=True, sharey=True, constrained_layout=True)
for axis, date_value in zip(axes.flat, hottest_days.index, strict=True):
    values = case_summer.loc[case_summer["date_local"].eq(date_value)]
    axis.plot(ordinary_2026_profile.index, ordinary_2026_profile, color=NEUTRAL, linestyle="--", label="Ordinary 2026 summer")
    axis.plot(values["local_hour"], values["load_mw"], color=ORANGE, marker="o", markersize=3.5, label="Selected day")
    axis.set_title(f"{date_value} — mean {hottest_days.loc[date_value, 'temperature_c']:.1f} °C")
    axis.set_xticks(range(0, 24, 3))
    axis.grid(axis="x", visible=False)
    format_mw_axis(axis.yaxis)
axes[0, 0].set_ylabel("Demand (MW)")
axes[1, 0].set_ylabel("Demand (MW)")
axes[1, 0].set_xlabel("Local hour")
axes[1, 1].set_xlabel("Local hour")
axes[0, 0].legend()
save_figure(fig, "case_2026_hottest_days.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)
"""
        ),
        markdown(
            """
**Observation.** The four hottest days are 23–26 June, led by 25 June at about 30.5 °C daily
mean in the project weather aggregate. Daily mean demand on 24–25 June is roughly 52.5–53.0
GW, with elevated afternoon and evening demand relative to the ordinary 2026 summer profile.

**Caveat.** These profiles are consistent with heat-sensitive demand, including possible
cooling use, but do not identify air conditioning or establish causality.
"""
        ),
        markdown(
            """
### Question 4 — Did intraday summer load shape differ on extreme days?

The same historical daily 99th-percentile threshold defines extreme days in both periods.
Color identifies period; line style identifies ordinary versus extreme days.
"""
        ),
        code(
            """
profiles = []
for frame, period in [(historical_summer, "2017–2023"), (case_summer, "2026")]:
    profile = (
        frame.assign(day_type=np.where(frame["project_extreme_day"], "Extreme", "Ordinary"))
        .groupby(["day_type", "local_hour"])["load_mw"]
        .mean()
        .reset_index()
    )
    profile["period"] = period
    profiles.append(profile)
intraday_comparison = pd.concat(profiles, ignore_index=True)

fig, ax = plt.subplots(figsize=(10.5, 6.0))
for period, color in [("2017–2023", NEUTRAL), ("2026", ORANGE)]:
    for day_type, linestyle in [("Ordinary", "--"), ("Extreme", "-")]:
        values = intraday_comparison.loc[
            intraday_comparison["period"].eq(period)
            & intraday_comparison["day_type"].eq(day_type)
        ]
        ax.plot(
            values["local_hour"],
            values["load_mw"],
            color=color,
            linestyle=linestyle,
            label=f"{period} {day_type.lower()}",
        )
ax.set_title("Summer intraday profiles on ordinary and extreme-temperature days")
ax.set_xlabel("Europe/Paris local hour")
ax.set_ylabel("Mean electricity demand (MW)")
ax.set_xticks(range(0, 24, 2))
format_mw_axis(ax.yaxis)
ax.grid(axis="x", visible=False)
ax.legend(ncol=2)
save_figure(fig, "case_2026_intraday_extreme_profiles.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)

profile_summary = pd.DataFrame(
    [
        {
            "period": "2017–2023",
            "extreme days": len(historical_extreme_dates),
            "ordinary mean MW": historical_summer.loc[~historical_summer["project_extreme_day"], "load_mw"].mean(),
            "extreme mean MW": historical_summer.loc[historical_summer["project_extreme_day"], "load_mw"].mean(),
        },
        {
            "period": "2026",
            "extreme days": len(case_extreme_dates),
            "ordinary mean MW": case_summer.loc[~case_summer["project_extreme_day"], "load_mw"].mean(),
            "extreme mean MW": case_summer.loc[case_summer["project_extreme_day"], "load_mw"].mean(),
        },
    ]
)
profile_summary.round(1)
"""
        ),
        markdown(
            """
**Observation.** Eight 2026 days exceed the historical daily 99th-percentile threshold,
compared with seven historical development days by construction. Mean demand is about 49.7 GW
on those 2026 extreme days versus 44.0 GW on ordinary 2026 summer days. The contrast is
visible from afternoon into evening and overnight.

**Caveat.** Extreme and ordinary groups have different dates, temperatures, weekdays, and
economic conditions. This is an unadjusted descriptive profile, not an estimated heat effect.
"""
        ),
        markdown(
            """
### Question 5 — What did the most intense seven-day period look like?

**Why do we care?** A mechanically selected week retains ramps, overnight conditions, and the
joint timing of temperature and demand without cherry-picking a visually convenient segment.
"""
        ),
        code(
            """
case_daily_for_week = case_daily.copy()
case_daily_for_week.index = pd.to_datetime(case_daily_for_week.index)
rolling_temperature = case_daily_for_week["temperature_c"].rolling(7, min_periods=7).mean()
warmest_week_end = rolling_temperature.idxmax()
warmest_week_start = warmest_week_end - pd.Timedelta(144, unit="h")
week_dates = set(pd.date_range(warmest_week_start, warmest_week_end, freq="D").date)
warmest_week = case_summer.loc[case_summer["date_local"].isin(week_dates)]

fig, ax = plt.subplots(figsize=(12, 5.8))
ax.plot(warmest_week["ts_paris"], warmest_week["load_mw"], color=ORANGE, label="2026 demand")
ax.set_title(f"Warmest seven-day case-study period: {warmest_week_start:%Y-%m-%d} to {warmest_week_end:%Y-%m-%d}")
ax.set_ylabel("Electricity demand (MW)")
ax.set_xlabel("Europe/Paris local date")
format_mw_axis(ax.yaxis)
ax.xaxis.set_major_locator(mdates.DayLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a\\n%b %d"))
ax.grid(axis="x", visible=False)

temperature_axis = ax.twinx()
temperature_axis.plot(
    warmest_week["ts_paris"],
    warmest_week["temperature_c"],
    color=PURPLE,
    linestyle="--",
    linewidth=1.5,
    label="Realized temperature",
)
temperature_axis.set_ylabel("Eight-station median temperature (°C)", color=PURPLE)
temperature_axis.grid(False)
save_figure(fig, "case_2026_warmest_week.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)

print(f"Warmest seven-day mean temperature: {rolling_temperature.max():.2f} °C")
print(f"Mean demand: {warmest_week['load_mw'].mean():,.0f} MW")
"""
        ),
        markdown(
            """
**Observation.** The mechanically selected warmest week is 21–27 June, entirely inside the
official 17–30 June heatwave. Its seven-day mean project temperature is about 29.5 °C. Demand
remains elevated through the hot weekday profiles and falls on the weekend despite continuing
heat, illustrating why calendar structure and temperature cannot be separated by inspection.
"""
        ),
        markdown("## Takeaways"),
        code(
            """
findings_2026 = pd.DataFrame(
    [
        {
            "2026 finding": "Upper-tail temperatures are much more frequent",
            "Historical reference": "2017–2023 summer hourly distribution",
            "Evidence": f"{100 * (case_summer['temperature_c'] > hourly_percentiles.loc[0.99]).mean():.1f}% of 2026 hours exceed the historical 99th percentile",
            "Stress-test implication": "Later audit errors by historical temperature percentile after the core model is frozen",
            "Caveat": "Eight-station median is not the official national thermal indicator",
        },
        {
            "2026 finding": "A small number of hours lie outside historical support",
            "Historical reference": f"Historical maximum {historical_maximum:.1f} °C",
            "Evidence": f"{outside_support.sum()} hours exceed the maximum; 2026 reaches {case_maximum:.1f} °C",
            "Stress-test implication": "Inspect extrapolation behaviour only after the 2024 benchmark is sealed",
            "Caveat": "The exceedance is small in magnitude and sample size",
        },
        {
            "2026 finding": "High-temperature demand follows the historical upward branch descriptively",
            "Historical reference": "Historical 2 °C-bin mean curve fixed before overlay",
            "Evidence": "The 36–38 °C bin is about 54.9 GW in both periods",
            "Stress-test implication": "Use the dense 2026 tail as an external robustness regime",
            "Caveat": "Unadjusted bin means do not establish a response function",
        },
        {
            "2026 finding": "Extreme-day profiles are elevated",
            "Historical reference": "Historical summer daily-temperature 99th percentile",
            "Evidence": f"{len(case_extreme_dates)} extreme days average {case_summer.loc[case_summer['project_extreme_day'], 'load_mw'].mean() / 1000:.1f} GW",
            "Stress-test implication": "Later compare frozen-model bias by extreme-day hour",
            "Caveat": "Consistent with heat-sensitive demand; not causal evidence of cooling",
        },
    ]
)
findings_2026
"""
        ),
        markdown(
            """
## Forecast-model stress test — future work only

This section is intentionally not implemented. After the core feature contract, model, and
2024 benchmark are frozen, the versioned 2026 snapshot may support an external stress test of
MAE, RMSE, bias, temperature-percentile error, and horizon-specific error.

No result in this notebook may feed backward into feature choice, lag length, transformation,
model selection, hyperparameter tuning, missing-value rules, or the 2024 protocol.
"""
        ),
    ]
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
    )


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), TARGET)
    print(TARGET.relative_to(ROOT))


if __name__ == "__main__":
    main()
