"""Generate the two reader-facing, reproducible EDA notebooks with nbformat."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIRECTORY = ROOT / "notebooks"


def markdown(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(source.strip())


def notebook(cells: list[nbf.NotebookNode]) -> nbf.NotebookNode:
    return nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
    )


def build_data_quality_notebook() -> nbf.NotebookNode:
    cells = [
        markdown(
            """
# Canonical data quality before modelling

## tl;dr

- The RTE target, national weather, and calendar have complete canonical grids over their
  intended grains. The hourly target preserves nine known October gaps as nulls.
- RTE provides 78,903 observed hourly targets: 78,902 definitive and one consolidated.
- The eight weather stations have only 100 missing station-hours in total; the national
  median remains available at all 78,912 UTC hours.
- All 78,912 RTE hours join to a unique French civil calendar date.
- UTC remains the elapsed-time modelling axis. Paris time is used only for civil
  interpretation. No target or weather value is repaired or imputed here.
"""
        ),
        markdown(
            """
## Context & methods

This notebook is a human-readable companion to the automated JSON quality reports. Those
reports and the canonical Parquet artifacts remain the sources of truth. The notebook does
not download, normalize, deduplicate, interpolate, fill, or otherwise repair source data.

### Key assumptions

- Timestamped observations use timezone-aware UTC.
- `calendar_day.date_local` is a French civil date, not an instant.
- Expected ranges are half-open for UTC data and explicit inclusive civil dates for the
  calendar.
- 2024 is inspected here only for coverage, schema, missingness, source quality, and pipeline
  integrity—not for model-directed behaviour.
"""
        ),
        code(
            """
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

ROOT = Path.cwd()
if not (ROOT / "artifacts").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from powercast.visualization import BLUE, save_figure, set_research_style

set_research_style()
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)
FIGURE_DIRECTORY = ROOT / "reports" / "figures"
"""
        ),
        markdown("## Data\n\n### 1. Load canonical artifacts and quality reports"),
        code(
            """
load_hourly = pd.read_parquet(ROOT / "artifacts/rte/load_hourly.parquet")
weather_hourly = pd.read_parquet(ROOT / "artifacts/meteo/weather_hourly.parquet")
weather_national = pd.read_parquet(ROOT / "artifacts/meteo/weather_fr_hourly.parquet")
weather_stations = pd.read_parquet(ROOT / "artifacts/meteo/weather_station.parquet")
calendar_day = pd.read_parquet(ROOT / "artifacts/calendar/calendar_day.parquet")

with (ROOT / "reports/rte_data_quality.json").open(encoding="utf-8") as stream:
    rte_quality = json.load(stream)
with (ROOT / "reports/meteo_data_quality.json").open(encoding="utf-8") as stream:
    meteo_quality = json.load(stream)
with (ROOT / "reports/calendar_data_quality.json").open(encoding="utf-8") as stream:
    calendar_quality = json.load(stream)

assert str(load_hourly["ts_utc"].dtype).endswith("UTC]")
assert str(weather_national["ts_utc"].dtype).endswith("UTC]")
"""
        ),
        markdown(
            """
## Results

### 2. Global coverage

**Question.** Do the canonical datasets cover their declared modelling grains without
duplicate keys or unexplained missing rows?

UTC timestamp tables and the French civil-date calendar are reported separately because they
represent different kinds of time.
"""
        ),
        code(
            """
expected_station_rows = len(weather_stations) * len(weather_national)
coverage = pd.DataFrame(
    [
        {
            "dataset": "RTE hourly target",
            "time semantics": "UTC hour",
            "start": load_hourly["ts_utc"].min(),
            "end": load_hourly["ts_utc"].max(),
            "expected rows": rte_quality["counts"]["canonical_hourly_rows"],
            "actual rows": len(load_hourly),
            "missing rows": 0,
            "duplicate keys": int(load_hourly["ts_utc"].duplicated().sum()),
        },
        {
            "dataset": "National weather",
            "time semantics": "UTC hour",
            "start": weather_national["ts_utc"].min(),
            "end": weather_national["ts_utc"].max(),
            "expected rows": meteo_quality["period"]["expected_hour_count"],
            "actual rows": len(weather_national),
            "missing rows": 0,
            "duplicate keys": int(weather_national["ts_utc"].duplicated().sum()),
        },
        {
            "dataset": "Station weather",
            "time semantics": "station × UTC hour",
            "start": weather_hourly["ts_utc"].min(),
            "end": weather_hourly["ts_utc"].max(),
            "expected rows": expected_station_rows,
            "actual rows": len(weather_hourly),
            "missing rows": 0,
            "duplicate keys": int(
                weather_hourly.duplicated(["station_id", "ts_utc"]).sum()
            ),
        },
        {
            "dataset": "French calendar",
            "time semantics": "Europe/Paris civil date",
            "start": calendar_day["date_local"].min(),
            "end": calendar_day["date_local"].max(),
            "expected rows": calendar_quality["period"]["expected_day_count"],
            "actual rows": len(calendar_day),
            "missing rows": calendar_quality["missing_expected_local_dates"],
            "duplicate keys": int(calendar_day["date_local"].duplicated().sum()),
        },
    ]
)
coverage
"""
        ),
        markdown(
            """
All four canonical grids have their expected row counts and unique keys. “Missing rows” here
means missing keys from the canonical grid; it is distinct from a retained row containing a
null observation.
"""
        ),
        markdown(
            """
### 3. RTE target quality

**Question.** Which hourly targets are observed, missing, or non-definitive?

The nine null rows must remain visible because the true demand observation is unavailable.
"""
        ),
        code(
            """
rte_summary = pd.Series(
    {
        "total hourly rows": len(load_hourly),
        "observed targets": int(load_hourly["load_mw"].notna().sum()),
        "missing targets": int(load_hourly["load_mw"].isna().sum()),
        "minimum timestamp": load_hourly["ts_utc"].min(),
        "maximum timestamp": load_hourly["ts_utc"].max(),
    },
    name="value",
)
display(rte_summary.to_frame())
display(
    load_hourly["observation_count"]
    .value_counts(dropna=False)
    .sort_index()
    .rename_axis("observation_count")
    .to_frame("hours")
)
display(
    load_hourly["target_quality_status"]
    .value_counts(dropna=False)
    .rename_axis("target_quality_status")
    .to_frame("hours")
)

missing_targets = load_hourly.loc[
    load_hourly["load_mw"].isna(),
    ["ts_utc", "load_mw", "observation_count", "target_quality_status"],
]
missing_targets
"""
        ),
        code(
            """
non_definitive = load_hourly.loc[
    load_hourly["load_mw"].notna()
    & load_hourly["target_quality_status"].ne("definitive")
].copy()
non_definitive["ts_paris"] = non_definitive["ts_utc"].dt.tz_convert("Europe/Paris")
non_definitive
"""
        ),
        markdown(
            """
The nine missing rows are the earlier UTC fold of each October transition from 2016 through
2024. They cannot be used as training labels or evaluation observations. The single
consolidated target is `2024-12-31 23:00 UTC`, which is `2025-01-01 00:00 Europe/Paris`.
A definitive-only benchmark can filter by source quality without deleting it from the
canonical table.
"""
        ),
        markdown(
            """
### 4. Weather quality

**Question.** Are station-level gaps large enough to compromise the national weather series?
"""
        ),
        code(
            """
station_quality = (
    weather_hourly.groupby("station_id")
    .agg(
        expected_hours=("ts_utc", "size"),
        observed_temperature_hours=("temperature_c", "count"),
    )
    .reset_index()
    .merge(weather_stations[["station_id", "station_name"]], on="station_id")
)
station_quality["missing_temperature_hours"] = (
    station_quality["expected_hours"] - station_quality["observed_temperature_hours"]
)
station_quality["coverage_percent"] = (
    100 * station_quality["observed_temperature_hours"] / station_quality["expected_hours"]
)
station_quality = station_quality.sort_values("missing_temperature_hours", ascending=False)
display(station_quality)

display(
    weather_hourly["temperature_quality_code"]
    .value_counts(dropna=False)
    .sort_index()
    .rename_axis("temperature_quality_code")
    .to_frame("station-hours")
)
quality_code_meanings = pd.DataFrame(
    [
        {"code": 0, "official meaning": "protected; definitively validated by a climatologist"},
        {"code": 1, "official meaning": "validated automatically or by a climatologist"},
        {"code": 2, "official meaning": "doubtful and under verification"},
        {"code": 9, "official meaning": "filtered; passed first-level filters/checks"},
    ]
).set_index("code")
display(quality_code_meanings)

quality_code_9 = weather_hourly.loc[
    weather_hourly["temperature_quality_code"].eq(9),
    ["station_id", "ts_utc", "temperature_c", "temperature_quality_status", "source_file"],
].merge(weather_stations[["station_id", "station_name"]], on="station_id")
display(quality_code_9)
display(
    weather_national["station_count"]
    .value_counts()
    .sort_index()
    .rename_axis("usable_station_count")
    .to_frame("hours")
)
print("Missing national temperatures:", int(weather_national["temperature_c"].isna().sum()))
"""
        ),
        code(
            """
fig, ax = plt.subplots(figsize=(9.5, 4.8))
plot_data = station_quality.sort_values("missing_temperature_hours")
bars = ax.barh(
    plot_data["station_name"], plot_data["missing_temperature_hours"], color=BLUE
)
for bar, coverage_percent in zip(bars, plot_data["coverage_percent"], strict=True):
    ax.text(
        bar.get_width() + 0.8,
        bar.get_y() + bar.get_height() / 2,
        f"{coverage_percent:.3f}% coverage",
        va="center",
        fontsize=9,
    )
ax.set_title("Station-level temperature gaps are very small")
ax.set_xlabel("Missing hourly temperature observations, 2016–2024")
ax.set_ylabel("")
ax.grid(axis="y", visible=False)
save_figure(fig, "weather_station_coverage.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)
"""
        ),
        markdown(
            """
There are 100 missing station temperatures among 631,296 station-hours. This is small and
unevenly distributed, but at least six stations remain usable at every hour. Consequently,
the national median has no missing hours. No station or national value is imputed.

The official Météo-France field description defines code `9` as *donnée filtrée*: the value
passed first-level filters/checks. The single occurrence is a reported `16.4 °C` at
Strasbourg-Entzheim on `2021-06-24 06:00 UTC`; it is not one of the missing records. The
canonical parser preserves it as `filtered`, and the national median includes it because only
code `2` observations are classified as doubtful and excluded. Source documentation:
`H_descriptif_champs.csv` in the official hourly climatology dataset.
"""
        ),
        markdown(
            """
### 5. Calendar quality and join integrity

**Question.** Can every UTC target hour receive deterministic French calendar information?
"""
        ),
        code(
            """
load_for_join = load_hourly[["ts_utc"]].copy()
load_for_join["date_local"] = (
    load_for_join["ts_utc"].dt.tz_convert("Europe/Paris").dt.date
)
calendar_join = load_for_join.merge(
    calendar_day, on="date_local", how="left", validate="many_to_one", indicator=True
)

calendar_summary = pd.Series(
    {
        "start local date": calendar_day["date_local"].min(),
        "end local date": calendar_day["date_local"].max(),
        "calendar rows": len(calendar_day),
        "duplicate local dates": int(calendar_day["date_local"].duplicated().sum()),
        "missing expected local dates": calendar_quality["missing_expected_local_dates"],
        "public-holiday dates": int(calendar_day["is_public_holiday"].sum()),
        "Zone A school-holiday dates": int(calendar_day["is_school_holiday_zone_a"].sum()),
        "Zone B school-holiday dates": int(calendar_day["is_school_holiday_zone_b"].sum()),
        "Zone C school-holiday dates": int(calendar_day["is_school_holiday_zone_c"].sum()),
        "all-zone school-holiday dates": int(
            calendar_day[
                [
                    "is_school_holiday_zone_a",
                    "is_school_holiday_zone_b",
                    "is_school_holiday_zone_c",
                ]
            ].all(axis=1).sum()
        ),
        "unmatched RTE hours": int(calendar_join["_merge"].ne("both").sum()),
    },
    name="value",
)
calendar_summary.to_frame()
"""
        ),
        markdown(
            """
The calendar is a complete civil-date dimension. Its extra `2025-01-01` row is required
because the final RTE hour maps to that date after conversion to Paris time.
"""
        ),
        markdown(
            """
### 6. Representative DST transitions

**Question.** Does the canonical representation preserve elapsed time while making French
civil-time behaviour interpretable?
"""
        ),
        code(
            """
def dst_window(start: str, end: str) -> pd.DataFrame:
    window = load_hourly.loc[
        load_hourly["ts_utc"].between(start, end, inclusive="left"),
        ["ts_utc", "load_mw", "observation_count", "target_quality_status"],
    ].copy()
    window["ts_paris"] = window["ts_utc"].dt.tz_convert("Europe/Paris")
    return window[["ts_utc", "ts_paris", "load_mw", "observation_count", "target_quality_status"]]

print("March 2024 transition")
display(dst_window("2024-03-31T00:00Z", "2024-03-31T05:00Z"))
print("October 2024 transition")
display(dst_window("2024-10-26T23:00Z", "2024-10-27T05:00Z"))
"""
        ),
        markdown(
            """
The March local clock skips directly from 01:xx to 03:xx; invalid source `02:xx` rows are
quarantined upstream. In October, the source lacks the earlier repeated-hour observations,
so the corresponding canonical UTC target remains null. UTC is the elapsed-time modelling
axis; Paris time is the civil/calendar interpretation. No target values were invented.
"""
        ),
        markdown("## Takeaways"),
        code(
            """
quality_summary = pd.DataFrame(
    [
        {
            "Issue": "9 missing RTE targets",
            "Status": "Known source limitation",
            "Modelling consequence": "Cannot fit or evaluate these labels; missing history stays explicit",
        },
        {
            "Issue": "Final consolidated target",
            "Status": "Known quality difference",
            "Modelling consequence": "Retain canonically; definitive-only benchmark may exclude it",
        },
        {
            "Issue": "Station-level weather gaps",
            "Status": "100 of 631,296 station-hours",
            "Modelling consequence": "National median remains complete with 6–8 stations",
        },
        {
            "Issue": "Calendar join",
            "Status": "Complete",
            "Modelling consequence": "Deterministic target-date calendar information is available",
        },
        {
            "Issue": "DST",
            "Status": "Explicitly handled",
            "Modelling consequence": "Use UTC for elapsed time and Paris time for behaviour",
        },
    ]
)
quality_summary
"""
        ),
        markdown(
            """
The canonical data are suitable for development-period EDA. The remaining high-severity
uncertainty is not row quality but operational information availability: retrospective RTE
and Météo-France archives do not fully reconstruct what data vintage was available at each
historical forecast origin.
"""
        ),
    ]
    return notebook(cells)


def build_eda_notebook() -> nbf.NotebookNode:
    cells = [
        markdown(
            """
# French electricity demand: exploratory analysis before feature engineering

## tl;dr

Using only target timestamps from `2017-01-01 <= ts_utc < 2024-01-01`:

- Demand has a strong annual cycle: mean winter demand is about 66.0 GW versus 43.7 GW in
  summer. Annual mean demand is lower in 2020, 2022, and 2023 than in 2017–2019, but this
  descriptive pattern is not by itself proof of a structural break.
- Intraday shape is stable enough to be meaningful but differs by season. The mean minimum
  occurs around 04:00 local; winter’s mean maximum occurs around 19:00, while warmer-season
  means peak around midday.
- Weekend demand averages roughly 5.9 GW below weekdays, with the largest mean profile gap
  near 08:00 local.
- Public holidays average about 6.7 GW below comparable non-holidays after coarse control for
  month, weekday, and local hour. School-holiday differences remain strongly confounded by
  season.
- Realized temperature has a nonlinear descriptive association with demand: the lowest
  binned mean occurs near 19 °C, while cold conditions correspond to sharply higher demand.
  This does not authorize future realized weather in an operational forecast.
- Demand is highly persistent: development-period correlations are approximately 0.94 at
  24 hours and 0.90 at 168 hours. Temporal validation must determine whether those candidate
  lags improve forecasting.
"""
        ),
        markdown(
            """
## Context & methods

This notebook is question-driven EDA, not a feature pipeline. It consumes the existing
canonical artifacts and never repairs or mutates them. Lag pairs exclude rows whose current
or historical observation is missing.

### Holdout rule

Model-directed analysis is restricted to the UTC development interval:

```text
2017-01-01 00:00 UTC <= ts_utc < 2024-01-01 00:00 UTC
```

The 2024 target is not used for seasonal analysis, relationships, lag selection, unusual
period selection, or modelling implications. Realized target-time temperature is used here
only to understand the physical relationship. Future operational weather features will need
an explicit availability rule.
"""
        ),
        code(
            """
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import FuncFormatter

ROOT = Path.cwd()
if not (ROOT / "artifacts").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from powercast.visualization import (
    BLUE,
    GOLD,
    GREEN,
    INK,
    NEUTRAL,
    ORANGE,
    PURPLE,
    RED,
    SEASON_COLORS,
    format_mw_axis,
    save_figure,
    set_research_style,
)

set_research_style()
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)
FIGURE_DIRECTORY = ROOT / "reports" / "figures"

DEVELOPMENT_START = pd.Timestamp("2017-01-01T00:00:00Z")
DEVELOPMENT_END = pd.Timestamp("2024-01-01T00:00:00Z")
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
"""
        ),
        markdown("## Data\n\n### 1. Load and join canonical inputs"),
        code(
            """
load_all = pd.read_parquet(ROOT / "artifacts/rte/load_hourly.parquet")
weather_all = pd.read_parquet(ROOT / "artifacts/meteo/weather_fr_hourly.parquet")
station_weather_all = pd.read_parquet(ROOT / "artifacts/meteo/weather_hourly.parquet")
stations = pd.read_parquet(ROOT / "artifacts/meteo/weather_station.parquet")
calendar = pd.read_parquet(ROOT / "artifacts/calendar/calendar_day.parquet")

analysis = load_all.merge(weather_all, on="ts_utc", validate="one_to_one")
analysis["ts_paris"] = analysis["ts_utc"].dt.tz_convert("Europe/Paris")
analysis["date_local"] = analysis["ts_paris"].dt.date
analysis = analysis.merge(calendar, on="date_local", validate="many_to_one")
analysis = analysis.loc[
    analysis["ts_utc"].ge(DEVELOPMENT_START)
    & analysis["ts_utc"].lt(DEVELOPMENT_END)
].copy()

assert analysis["ts_utc"].min() == DEVELOPMENT_START
assert analysis["ts_utc"].max() < DEVELOPMENT_END
assert analysis["ts_utc"].dt.year.max() == 2023
assert not analysis["ts_utc"].duplicated().any()

analysis["year_utc"] = analysis["ts_utc"].dt.year
analysis["month"] = analysis["ts_paris"].dt.month
analysis["local_hour"] = analysis["ts_paris"].dt.hour
analysis["weekday_number"] = analysis["ts_paris"].dt.dayofweek
analysis["weekday"] = pd.Categorical(
    analysis["ts_paris"].dt.day_name(), categories=WEEKDAY_ORDER, ordered=True
)
analysis["is_weekend"] = analysis["weekday_number"].ge(5)
analysis["season"] = pd.Categorical(
    np.select(
        [
            analysis["month"].isin([12, 1, 2]),
            analysis["month"].isin([3, 4, 5]),
            analysis["month"].isin([6, 7, 8]),
        ],
        ["Winter", "Spring", "Summer"],
        default="Autumn",
    ),
    categories=SEASON_ORDER,
    ordered=True,
)
analysis["school_zone_count"] = analysis[
    [
        "is_school_holiday_zone_a",
        "is_school_holiday_zone_b",
        "is_school_holiday_zone_c",
    ]
].sum(axis=1)
analysis["school_holiday_group"] = pd.Categorical(
    np.select(
        [analysis["school_zone_count"].eq(0), analysis["school_zone_count"].eq(3)],
        ["No zones", "All zones"],
        default="Some zones",
    ),
    categories=["No zones", "Some zones", "All zones"],
    ordered=True,
)

print(f"Development rows: {len(analysis):,}")
print(f"Observed target rows: {analysis['load_mw'].notna().sum():,}")
print(f"Explicitly missing target rows: {analysis['load_mw'].isna().sum():,}")
print(f"UTC range: {analysis['ts_utc'].min()} to {analysis['ts_utc'].max()}")
"""
        ),
        markdown(
            """
The development frame contains 61,344 UTC-hour rows and seven explicit October target gaps.
The UTC split is authoritative even though the final UTC hour has local civil date
`2024-01-01` in Paris.
"""
        ),
        markdown(
            """
### 2. Pre-2024 validation of the frozen weather-station set

**Question.** Do the eight frozen stations independently satisfy the documented coverage and
quality rule without using 2024?

Selection must depend on geography, continuity, coverage, and source quality—not electricity
demand.
"""
        ),
        code(
            """
pre_holdout_station_weather = station_weather_all.loc[
    station_weather_all["ts_utc"].lt(DEVELOPMENT_END)
].copy()
station_holdout_audit = (
    pre_holdout_station_weather.groupby("station_id")
    .agg(
        expected_hours=("ts_utc", "size"),
        observed_hours=("temperature_c", "count"),
        earliest_hour=("ts_utc", "min"),
        latest_hour=("ts_utc", "max"),
    )
    .reset_index()
    .merge(
        stations[["station_id", "station_name", "geographic_role"]],
        on="station_id",
        validate="one_to_one",
    )
)
station_holdout_audit["missing_hours"] = (
    station_holdout_audit["expected_hours"] - station_holdout_audit["observed_hours"]
)
station_holdout_audit["coverage_percent"] = (
    100 * station_holdout_audit["observed_hours"] / station_holdout_audit["expected_hours"]
)
station_holdout_audit["passes_99_percent"] = station_holdout_audit[
    "coverage_percent"
].ge(99.0)
station_holdout_audit.sort_values("coverage_percent")
"""
        ),
        markdown(
            """
**Answer: all eight pass independently.** Each geographically distinct frozen station exceeds
99.95% coverage over 2016–2023, has continuous period presence, and retains its intended
geographic role. Thus the set does not rely on 2024 coverage to satisfy the documented rule.

This is not proof that these exact eight stations would be selected by re-ranking the full
universe of French candidates: that universe is not re-evaluated here. The demonstrated claim
is narrower and reproducible—all eight frozen stations satisfy the acceptance criteria using
pre-2024 data, without consulting electricity demand.
"""
        ),
        markdown("## Results"),
        markdown(
            """
### Question 1 — What does French electricity demand look like over time?

**Why do we care?** Long-run level changes, annual cycles, and exceptional periods determine
whether a single stationary description is credible. Aggregation is used only for readable
overview plots; representative periods retain hourly resolution.
"""
        ),
        code(
            """
daily = (
    analysis.set_index("ts_utc")
    .resample("D")
    .agg(load_mw=("load_mw", "mean"), temperature_c=("temperature_c", "mean"))
)
weekly = daily.resample("W-MON", label="left", closed="left").agg(
    load_mw=("load_mw", "mean"), temperature_c=("temperature_c", "mean")
)
annual_summary = analysis.groupby("year_utc")["load_mw"].agg(
    observed_hours="count", mean_mw="mean", median_mw="median", std_mw="std"
)
display(annual_summary.round(1))

fig, ax = plt.subplots(figsize=(12, 5.6))
ax.plot(weekly.index, weekly["load_mw"], color=BLUE, linewidth=1.8)
ax.set_title("Weekly mean French electricity demand, 2017–2023")
ax.set_ylabel("Electricity demand (MW)")
ax.set_xlabel("")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(pd.Timestamp("2017-01-01"), pd.Timestamp("2023-12-31 23:59:59"))
format_mw_axis(ax.yaxis)
ax.grid(axis="x", visible=False)
save_figure(fig, "load_long_run.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)
"""
        ),
        code(
            """
# Objective representative resolutions: choose the year, month, and week whose mean is
# closest to the enclosing development-period mean.
representative_year = int((annual_summary["mean_mw"] - analysis["load_mw"].mean()).abs().idxmin())
year_data = analysis.loc[analysis["year_utc"].eq(representative_year)].copy()
month_means = year_data.groupby("month")["load_mw"].mean()
representative_month = int((month_means - year_data["load_mw"].mean()).abs().idxmin())
month_data = year_data.loc[year_data["month"].eq(representative_month)].copy()
month_data["week_start"] = month_data["ts_paris"].dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
week_means = month_data.groupby("week_start")["load_mw"].mean()
representative_week = week_means.sub(month_data["load_mw"].mean()).abs().idxmin()
week_data = month_data.loc[month_data["week_start"].eq(representative_week)]

fig, axes = plt.subplots(3, 1, figsize=(12, 11))
fig.subplots_adjust(hspace=0.48)
year_daily = year_data.set_index("ts_utc")["load_mw"].resample("D").mean()
axes[0].plot(year_daily.index, year_daily, color=BLUE, linewidth=1.4)
axes[0].set_title(f"Representative year: {representative_year} (daily mean)")
axes[0].set_ylabel("Demand (MW)")
month_daily = month_data.set_index("ts_utc")["load_mw"].resample("D").mean()
axes[1].plot(month_daily.index, month_daily, color=GREEN, linewidth=1.8, marker="o")
axes[1].set_title(
    f"Representative month: {pd.Timestamp(representative_year, representative_month, 1):%B %Y} (daily mean)"
)
axes[1].set_ylabel("Demand (MW)")
axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=5))
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
axes[2].plot(week_data["ts_paris"], week_data["load_mw"], color=ORANGE, linewidth=1.8)
axes[2].set_title(f"Representative week beginning {representative_week:%Y-%m-%d} (hourly)")
axes[2].set_ylabel("Demand (MW)")
axes[2].set_xlabel("Europe/Paris local time")
axes[2].xaxis.set_major_locator(mdates.DayLocator(interval=1))
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%a\\n%b %d"))
for axis in axes:
    format_mw_axis(axis.yaxis)
    axis.grid(axis="x", visible=False)
save_figure(fig, "load_multi_resolution.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)

print(
    {"representative_year": representative_year,
     "representative_month": representative_month,
     "representative_week": representative_week.date()}
)
"""
        ),
        markdown(
            """
**What do we observe?** The annual cycle dominates the long-run view. Mean demand declines
from approximately 54.7 GW in 2017 to 49.7 GW in 2023, with a pronounced low level in 2020
and a partial rebound in 2021. These changes may reflect weather, economic activity, energy
prices, efficiency, and societal disruptions; the figure alone cannot identify causes or
prove a permanent structural break.

**Possible modelling implication.** Year-aware validation and seasonal structure deserve
attention. No event-specific or trend feature is justified solely by this plot.
"""
        ),
        markdown(
            """
### Question 2 — What is the intraday demand structure?

**Why do we care?** Electricity use follows human schedules expressed in French civil time.
The UTC target is converted to `Europe/Paris` only for behavioural grouping.
"""
        ),
        code(
            """
intraday = (
    analysis.groupby(["season", "local_hour"], observed=True)["load_mw"]
    .agg(mean_mw="mean", median_mw="median", observations="count")
    .reset_index()
)

fig, ax = plt.subplots(figsize=(10.5, 6.2))
for season in SEASON_ORDER:
    values = intraday.loc[intraday["season"].eq(season)]
    ax.plot(
        values["local_hour"], values["mean_mw"], label=season,
        color=SEASON_COLORS[season], marker="o", markersize=3.5,
    )
ax.set_title("Mean intraday demand profiles by season")
ax.set_xlabel("Local hour (Europe/Paris)")
ax.set_ylabel("Mean electricity demand (MW)")
ax.set_xticks(range(24))
format_mw_axis(ax.yaxis)
ax.grid(axis="x", visible=False)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01))
save_figure(fig, "intraday_profiles_by_season.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)

season_extrema = pd.concat(
    [
        intraday.loc[intraday.groupby("season", observed=True)["mean_mw"].idxmin()].assign(kind="minimum"),
        intraday.loc[intraday.groupby("season", observed=True)["mean_mw"].idxmax()].assign(kind="maximum"),
    ]
).sort_values(["season", "kind"])
season_extrema
"""
        ),
        markdown(
            """
**What do we observe?** All seasons reach their mean minimum near 04:00 local. Winter has
the highest level and a pronounced mean evening maximum near 19:00. Spring, summer, and
autumn mean profiles reach their broad maximum around midday. The difference is therefore
both a level shift and a change in daily shape.

**Possible modelling implication.** Local hour, season, and their interaction are defensible
candidates for later validation. Local-hour features must remain DST-aware.
"""
        ),
        markdown(
            """
### Question 3 — What is the weekly structure?

**Why do we care?** Unconditional weekday averages can hide hour-specific weekend effects.
"""
        ),
        code(
            """
weekday_hour = analysis.pivot_table(
    index="weekday", columns="local_hour", values="load_mw", aggfunc="mean", observed=True
).reindex(WEEKDAY_ORDER)
weekend_profile = (
    analysis.assign(day_type=np.where(analysis["is_weekend"], "Weekend", "Weekday"))
    .groupby(["day_type", "local_hour"])["load_mw"]
    .mean()
    .unstack("day_type")
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
image = axes[0].imshow(weekday_hour, aspect="auto", cmap="Blues")
axes[0].set_title("Mean demand by weekday and local hour")
axes[0].set_xlabel("Local hour")
axes[0].set_ylabel("")
axes[0].set_xticks(range(0, 24, 2))
axes[0].set_yticks(range(7), WEEKDAY_ORDER)
axes[0].grid(False)
colorbar = fig.colorbar(
    image, ax=axes[0], orientation="horizontal", fraction=0.08, pad=0.14
)
colorbar.set_label("Mean electricity demand (MW)")
colorbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))

axes[1].plot(weekend_profile.index, weekend_profile["Weekday"], color=BLUE, label="Weekday")
axes[1].plot(
    weekend_profile.index, weekend_profile["Weekend"], color=GOLD, linestyle="--", label="Weekend"
)
axes[1].set_title("Weekday and weekend intraday profiles")
axes[1].set_xlabel("Local hour")
axes[1].set_ylabel("Mean electricity demand (MW)")
axes[1].set_xticks(range(0, 24, 2))
format_mw_axis(axes[1].yaxis)
axes[1].grid(axis="x", visible=False)
axes[1].legend()
save_figure(fig, "weekday_weekend_profiles.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)

weekday_weekend_summary = analysis.groupby("is_weekend")["load_mw"].agg(
    observed_hours="count", mean_mw="mean", median_mw="median"
)
profile_gap = weekend_profile["Weekday"] - weekend_profile["Weekend"]
display(weekday_weekend_summary.round(1))
print(f"Mean weekday-minus-weekend profile gap: {profile_gap.mean():,.0f} MW")
print(f"Largest profile gap: {profile_gap.max():,.0f} MW at {profile_gap.idxmax():02d}:00 local")
"""
        ),
        markdown(
            """
**What do we observe?** Saturday and Sunday are lower than weekdays, especially during the
morning. The mean weekday-minus-weekend profile difference is about 5.9 GW and peaks near
08:00 at roughly 11.2 GW. Tuesday through Thursday have the highest unconditional means.

**Possible modelling implication.** Day of week and a weekend interaction with local hour
are worth testing. The pattern remains descriptive rather than causal.
"""
        ),
        markdown(
            """
### Question 4 — What is the annual and seasonal structure?

**Why do we care?** Demand level and daily shape change jointly through the year.
"""
        ),
        code(
            """
month_hour = analysis.pivot_table(
    index="month", columns="local_hour", values="load_mw", aggfunc="mean"
).reindex(range(1, 13))
monthly_summary = analysis.groupby("month")["load_mw"].agg(
    observed_hours="count", mean_mw="mean", median_mw="median"
)

fig, ax = plt.subplots(figsize=(11.5, 6.2))
image = ax.imshow(month_hour, aspect="auto", cmap="cividis")
ax.set_title("Mean electricity demand by month and local hour")
ax.set_xlabel("Local hour (Europe/Paris)")
ax.set_ylabel("Month")
ax.set_xticks(range(0, 24, 2))
ax.set_yticks(range(12), [pd.Timestamp(2020, month, 1).strftime("%b") for month in range(1, 13)])
ax.grid(False)
colorbar = fig.colorbar(image, ax=ax, pad=0.02)
colorbar.set_label("Mean electricity demand (MW)")
colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
save_figure(fig, "load_hour_month_heatmap.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)

display(monthly_summary.round(1))
display(
    analysis.groupby("season", observed=True)["load_mw"]
    .agg(observed_hours="count", mean_mw="mean", median_mw="median")
    .round(1)
)
"""
        ),
        markdown(
            """
**What do we observe?** January has the highest monthly mean at approximately 69.2 GW;
August has the lowest at approximately 42.1 GW. Mean winter demand is about 66.0 GW versus
43.7 GW in summer. The heatmap also shows that winter’s evening demand remains high after the
midday period.

**Possible modelling implication.** Month, day-of-year seasonality, and interactions with
local hour are plausible hypotheses. Monthly aggregation is not a replacement for hourly
features.
"""
        ),
        markdown(
            """
### Question 5 — Do public holidays matter descriptively?

**Why do we care?** A raw holiday comparison is confounded by season and weekday. We compare
each holiday hour with the mean of non-holidays in the same month, weekday, and local hour.
This is a descriptive adjustment, not a causal estimate.
"""
        ),
        code(
            """
non_holiday_baseline = (
    analysis.loc[~analysis["is_public_holiday"]]
    .groupby(["month", "weekday_number", "local_hour"])["load_mw"]
    .mean()
    .rename("comparable_non_holiday_mw")
)
analysis = analysis.join(
    non_holiday_baseline, on=["month", "weekday_number", "local_hour"]
)
analysis["public_holiday_residual_mw"] = (
    analysis["load_mw"] - analysis["comparable_non_holiday_mw"]
)
holiday_rows = analysis.loc[analysis["is_public_holiday"]]

holiday_profile = holiday_rows.groupby("local_hour").agg(
    holiday_mean_mw=("load_mw", "mean"),
    comparable_mean_mw=("comparable_non_holiday_mw", "mean"),
    residual_mean_mw=("public_holiday_residual_mw", "mean"),
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
axes[0].plot(holiday_profile.index, holiday_profile["comparable_mean_mw"], color=NEUTRAL, label="Comparable non-holiday")
axes[0].plot(holiday_profile.index, holiday_profile["holiday_mean_mw"], color=RED, label="Public holiday")
axes[0].set_title("Public-holiday and comparable profiles")
axes[0].set_xlabel("Local hour")
axes[0].set_ylabel("Mean electricity demand (MW)")
axes[0].set_xticks(range(0, 24, 2))
format_mw_axis(axes[0].yaxis)
axes[0].grid(axis="x", visible=False)
axes[0].legend()

axes[1].axhline(0, color=INK, linewidth=1.0)
axes[1].plot(holiday_profile.index, holiday_profile["residual_mean_mw"], color=RED, marker="o")
axes[1].fill_between(holiday_profile.index, holiday_profile["residual_mean_mw"], 0, color=RED, alpha=0.12)
axes[1].set_title("Holiday deviation after coarse calendar matching")
axes[1].set_xlabel("Local hour")
axes[1].set_ylabel("Mean deviation (MW)")
axes[1].set_xticks(range(0, 24, 2))
format_mw_axis(axes[1].yaxis)
axes[1].grid(axis="x", visible=False)
save_figure(fig, "holiday_load_profiles.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)

holiday_summary = holiday_rows.groupby("public_holiday_name").agg(
    holiday_dates=("date_local", "nunique"),
    observed_hours=("load_mw", "count"),
    mean_load_mw=("load_mw", "mean"),
    mean_comparable_deviation_mw=("public_holiday_residual_mw", "mean"),
).sort_values("mean_comparable_deviation_mw")
print(f"Public-holiday dates: {holiday_rows['date_local'].nunique()}")
print(f"Mean comparable deviation: {holiday_rows['public_holiday_residual_mw'].mean():,.0f} MW")
new_year_dates = holiday_rows.loc[
    holiday_rows["public_holiday_name"].eq("1er janvier"), "date_local"
].value_counts().sort_index()
print("New Year local-date hour counts:")
display(new_year_dates.rename("UTC hours in development frame").to_frame())
holiday_summary.round(1)
"""
        ),
        markdown(
            """
**What do we observe?** Across 78 development-period public-holiday dates, demand averages
about 6.7 GW below the coarse matched non-holiday profile. Christmas, New Year, and
Toussaint show particularly large descriptive deviations. Holiday labels have small samples
(typically seven dates), and school holidays or unusual events can still confound them.

The New Year table contains eight local dates even though the UTC development interval spans
seven complete calendar years. This is correct boundary behaviour: `2023-12-31 23:00 UTC` is
`2024-01-01 00:00 Europe/Paris`, so one final development-period UTC hour receives the 2024
local holiday label. No `ts_utc >= 2024-01-01 00:00 UTC` enters the analysis; the extra civil
date is not use of the 2024 forecasting holdout.

**Possible modelling implication.** Public-holiday indicators and perhaps holiday identity
are candidates for temporal validation; the analysis does not establish a causal effect.
"""
        ),
        markdown(
            """
### Question 6 — Do school holidays matter descriptively?

**Why do we care?** School holidays may alter residential and commercial schedules, but they
are tightly linked to season. The earlier baseline excluded public holidays but still included
school-holiday observations in its reference population. Here the reference is cleaner:
non-public-holiday observations with no school zone on holiday, matched by month × weekday ×
local hour where such an unexposed cell exists.
"""
        ),
        code(
            """
school_reference = analysis.loc[
    ~analysis["is_public_holiday"] & analysis["school_zone_count"].eq(0)
]
school_baseline = school_reference.groupby(
    ["month", "weekday_number", "local_hour"], observed=True
)["load_mw"].agg(
    school_baseline_mean_mw="mean",
    school_baseline_median_mw="median",
)
school_comparison = analysis.loc[~analysis["is_public_holiday"]].join(
    school_baseline, on=["month", "weekday_number", "local_hour"]
)
school_comparison["baseline_supported"] = school_comparison[
    "school_baseline_mean_mw"
].notna()
school_supported = school_comparison.loc[school_comparison["baseline_supported"]].copy()
school_supported["school_residual_mw"] = (
    school_supported["load_mw"] - school_supported["school_baseline_mean_mw"]
)

school_profile = (
    school_supported.groupby(["school_holiday_group", "local_hour"], observed=True)
    .agg(
        mean_load_mw=("load_mw", "mean"),
        mean_residual_mw=("school_residual_mw", "mean"),
    )
    .reset_index()
)

school_colors = {"No zones": NEUTRAL, "Some zones": PURPLE, "All zones": ORANGE}
fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
for group in ["No zones", "Some zones", "All zones"]:
    values = school_profile.loc[school_profile["school_holiday_group"].eq(group)]
    axes[0].plot(values["local_hour"], values["mean_load_mw"], color=school_colors[group], label=group)
    axes[1].plot(values["local_hour"], values["mean_residual_mw"], color=school_colors[group], label=group)
axes[0].set_title("Raw profiles by school-holiday coverage")
axes[0].set_ylabel("Mean electricity demand (MW)")
axes[1].set_title("Deviation from no-school calendar baseline")
axes[1].set_ylabel("Mean deviation (MW)")
axes[1].axhline(0, color=INK, linewidth=1.0)
for axis in axes:
    axis.set_xlabel("Local hour")
    axis.set_xticks(range(0, 24, 2))
    axis.grid(axis="x", visible=False)
    format_mw_axis(axis.yaxis)
axes[0].legend(ncol=3)
save_figure(fig, "school_holiday_profiles.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)

school_total = school_comparison.groupby("school_holiday_group", observed=True).agg(
    eligible_local_dates=("date_local", "nunique"),
    eligible_hours=("load_mw", "count"),
)
school_summary = school_supported.groupby("school_holiday_group", observed=True).agg(
    supported_local_dates=("date_local", "nunique"),
    supported_hours=("load_mw", "count"),
    mean_load_mw=("load_mw", "mean"),
    mean_deviation_mw=("school_residual_mw", "mean"),
    median_deviation_mw=("school_residual_mw", "median"),
).join(school_total)
school_summary["unsupported_hours"] = (
    school_summary["eligible_hours"] - school_summary["supported_hours"]
)
school_summary.round(1)
"""
        ),
        markdown(
            """
**What do we observe?** Raw means differ strongly, but much of that contrast follows the
seasonal calendar. With the cleaner reference, supported some-zone observations average about
2.1 GW below the matched no-school baseline; supported all-zone observations average about
1.6 GW below it. This materially differs from the earlier contaminated-reference result,
where some-zone dates were near zero and all-zone dates were about 1.2 GW lower.

The strict month matching has an important support limit: August has no no-zone school-day
reference in these years, so 5,040 all-zone August hours (210 local dates) are excluded from
the adjusted comparison rather than assigned a fabricated baseline. The raw profile still
shows those observations. Mean and median deviations also differ, indicating a skewed mixture
of dates and events; neither estimate is causal.

**Possible modelling implication.** Zone indicators may be worth testing, but the evidence is
weaker and more confounded than for public holidays. Validation should decide whether zone
detail adds value beyond month, weekday, and public-holiday information.
"""
        ),
        markdown(
            """
### Question 7 — How does realized temperature relate to demand?

**Why do we care?** Temperature is physically related to heating and cooling demand. Realized
target-time temperature is permitted here only for descriptive understanding and is not an
operationally available future feature.
"""
        ),
        code(
            """
temperature_edges = np.arange(
    np.floor(analysis["temperature_c"].min() / 2) * 2,
    np.ceil(analysis["temperature_c"].max() / 2) * 2 + 2,
    2,
)
analysis["temperature_bin"] = pd.cut(
    analysis["temperature_c"], bins=temperature_edges, right=False
)
temperature_bins = analysis.groupby("temperature_bin", observed=True).agg(
    observations=("load_mw", "count"),
    mean_load_mw=("load_mw", "mean"),
    median_load_mw=("load_mw", "median"),
    mean_temperature_c=("temperature_c", "mean"),
).query("observations >= 100")
season_temperature = analysis.groupby(
    ["season", "temperature_bin"], observed=True
).agg(
    observations=("load_mw", "count"),
    mean_load_mw=("load_mw", "mean"),
    mean_temperature_c=("temperature_c", "mean"),
).query("observations >= 50").reset_index()

scatter_sample = analysis.dropna(subset=["load_mw", "temperature_c"]).sample(
    n=6000, random_state=2023
)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)
axes[0].scatter(
    scatter_sample["temperature_c"], scatter_sample["load_mw"],
    s=8, alpha=0.07, color=BLUE, rasterized=True,
)
axes[0].plot(
    temperature_bins["mean_temperature_c"], temperature_bins["mean_load_mw"],
    color=ORANGE, marker="o", label="2 °C-bin mean",
)
axes[0].plot(
    temperature_bins["mean_temperature_c"], temperature_bins["median_load_mw"],
    color=INK, linestyle="--", marker="s", markersize=3.5, label="2 °C-bin median",
)
axes[0].set_title("Load and realized national temperature")
axes[0].set_xlabel("Realized national temperature (°C)")
axes[0].set_ylabel("Electricity demand (MW)")
format_mw_axis(axes[0].yaxis)
axes[0].grid(axis="x", visible=False)
axes[0].legend()

for season in SEASON_ORDER:
    values = season_temperature.loc[season_temperature["season"].eq(season)]
    axes[1].plot(
        values["mean_temperature_c"], values["mean_load_mw"],
        color=SEASON_COLORS[season], marker="o", markersize=3.5, label=season,
    )
axes[1].set_title("Temperature-demand association by season")
axes[1].set_xlabel("Realized national temperature (°C)")
axes[1].set_ylabel("Mean electricity demand (MW)")
format_mw_axis(axes[1].yaxis)
axes[1].grid(axis="x", visible=False)
axes[1].legend(ncol=2)
save_figure(fig, "load_temperature_relationship.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)

minimum_bin = temperature_bins.loc[temperature_bins["mean_load_mw"].idxmin()]
print(f"Overall Pearson correlation: {analysis[['load_mw', 'temperature_c']].corr().iloc[0, 1]:.3f}")
print(
    f"Lowest binned mean: {minimum_bin['mean_load_mw']:,.0f} MW at "
    f"approximately {minimum_bin['mean_temperature_c']:.1f} °C "
    f"(n={int(minimum_bin['observations']):,})"
)
temperature_bins.round(1)
"""
        ),
        markdown(
            """
**What do we observe?** Demand rises steeply in cold conditions. The lowest overall binned
mean is near 19 °C; demand rises modestly at hotter temperatures, but the hot tail is smaller
and strongly seasonal. Seasonal curves do not coincide, confirming that temperature alone
does not explain the annual cycle.

**Possible modelling implication.** Nonlinear temperature transformations are a plausible
future hypothesis. Operational use requires an explicit weather availability lag or genuine
historical weather forecasts; this EDA does not authorize realized future temperature.
"""
        ),
        markdown(
            """
### Question 8 — How persistent is demand?

**Why do we care?** Persistence determines whether previous-day and previous-week seasonal
baselines are empirically sensible. Lag pairs with a missing current or historical
observation are excluded; no gap is filled.
"""
        ),
        code(
            """
load_indexed = load_all.set_index("ts_utc")["load_mw"]
lag_rows = []
for lag in [1, 24, 48, 168, 336]:
    candidate = load_indexed.shift(lag).reindex(analysis["ts_utc"]).reset_index(drop=True)
    analysis[f"load_lag_{lag}h"] = candidate.to_numpy()
    pairs = analysis[["load_mw", f"load_lag_{lag}h"]].dropna()
    lag_rows.append(
        {
            "lag_hours": lag,
            "valid_pairs": len(pairs),
            "excluded_pairs": len(analysis) - len(pairs),
            "pearson_correlation": pairs.corr().iloc[0, 1],
            "mean_absolute_difference_mw": (
                pairs["load_mw"] - pairs[f"load_lag_{lag}h"]
            ).abs().mean(),
        }
    )
lag_summary = pd.DataFrame(lag_rows).set_index("lag_hours")
display(lag_summary.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
for axis, lag, color in zip(axes, [24, 168], [BLUE, PURPLE], strict=True):
    pairs = analysis[["load_mw", f"load_lag_{lag}h"]].dropna()
    sample = pairs.sample(n=min(10000, len(pairs)), random_state=lag)
    axis.scatter(sample[f"load_lag_{lag}h"], sample["load_mw"], s=7, alpha=0.08, color=color, rasterized=True)
    lower = min(sample.min())
    upper = max(sample.max())
    axis.plot([lower, upper], [lower, upper], color=INK, linestyle="--", linewidth=1.1, label="Equality")
    axis.set_title(f"Current demand vs {lag}-hour lag")
    axis.set_xlabel(f"Demand {lag} hours earlier (MW)")
    axis.set_ylabel("Current demand (MW)")
    format_mw_axis(axis.xaxis)
    format_mw_axis(axis.yaxis)
    axis.grid(axis="x", visible=False)
    axis.legend()
save_figure(fig, "load_persistence.png", directory=FIGURE_DIRECTORY, pdf=True)
plt.show()
plt.close(fig)
"""
        ),
        markdown(
            """
**What do we observe?** One-hour persistence is extremely strong. Correlations remain about
0.94 at 24 hours and 0.90 at 168 hours, with mean absolute differences of roughly 2.8 GW and
3.6 GW respectively. The 48-hour and 336-hour relationships are weaker.

**Possible modelling implication.** Previous-day and previous-week seasonal baselines are
empirically sensible next experiments. Correlation does not prove that every lag is safe at
every forecast horizon; later construction must enforce availability at the forecast origin.
"""
        ),
        markdown(
            """
### Question 9 — What happens during objectively selected representative periods?

**Why do we care?** Full-period averages hide ramps and short-lived temperature conditions.
Weeks are selected mechanically: winter/summer weeks closest to their seasonal median demand,
and the coldest/warmest weeks by mean realized temperature.
"""
        ),
        code(
            """
daily_local = analysis.groupby("date_local").agg(
    load_mw=("load_mw", "mean"),
    temperature_c=("temperature_c", "mean"),
    season=("season", lambda values: values.mode().iloc[0]),
)
daily_local.index = pd.to_datetime(daily_local.index)
weekly_local = daily_local.resample("W-MON", label="left", closed="left").agg(
    load_mw=("load_mw", "mean"),
    temperature_c=("temperature_c", "mean"),
    season=("season", lambda values: values.mode().iloc[0]),
    days=("load_mw", "count"),
)
weekly_local = weekly_local.loc[weekly_local["days"].eq(7)]

selected_weeks = {}
for season in ["Winter", "Summer"]:
    candidates = weekly_local.loc[weekly_local["season"].eq(season)]
    seasonal_median = candidates["load_mw"].median()
    selected_weeks[f"Typical {season.lower()}"] = (
        candidates["load_mw"].sub(seasonal_median).abs().idxmin()
    )
selected_weeks["Coldest"] = weekly_local["temperature_c"].idxmin()
selected_weeks["Warmest"] = weekly_local["temperature_c"].idxmax()

selected_week_data = {}
for label, week_start in selected_weeks.items():
    week_start_timestamp = pd.Timestamp(week_start)
    week_end = week_start_timestamp + pd.Timedelta(168, unit="h")
    selected_week_data[label] = analysis.loc[
        analysis["ts_paris"]
        .dt.tz_localize(None)
        .between(week_start_timestamp, week_end, inclusive="left")
    ]

selected_values = pd.concat(selected_week_data.values(), ignore_index=True)
load_range = selected_values["load_mw"].max() - selected_values["load_mw"].min()
temperature_range = (
    selected_values["temperature_c"].max() - selected_values["temperature_c"].min()
)
common_load_limits = (
    selected_values["load_mw"].min() - 0.04 * load_range,
    selected_values["load_mw"].max() + 0.04 * load_range,
)
common_temperature_limits = (
    selected_values["temperature_c"].min() - 0.04 * temperature_range,
    selected_values["temperature_c"].max() + 0.04 * temperature_range,
)

fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
for axis, (label, week_start) in zip(axes.flat, selected_weeks.items(), strict=True):
    values = selected_week_data[label]
    axis.plot(values["ts_paris"], values["load_mw"], color=BLUE, linewidth=1.6, label="Demand")
    axis.set_title(f"{label} week — {week_start:%Y-%m-%d}")
    axis.set_ylabel("Demand (MW)")
    axis.set_ylim(common_load_limits)
    axis.xaxis.set_major_locator(mdates.DayLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    format_mw_axis(axis.yaxis)
    axis.grid(axis="x", visible=False)
    temperature_axis = axis.twinx()
    temperature_axis.plot(values["ts_paris"], values["temperature_c"], color=ORANGE, linestyle="--", linewidth=1.2, alpha=0.85)
    temperature_axis.set_ylabel("Temperature (°C)", color=ORANGE)
    temperature_axis.set_ylim(common_temperature_limits)
    temperature_axis.grid(False)
fig.suptitle("Representative weeks on common demand and temperature scales", fontsize=16)
save_figure(fig, "representative_periods.png", directory=FIGURE_DIRECTORY)
plt.show()
plt.close(fig)

pd.DataFrame(
    [
        {
            "selection": label,
            "week_start": week_start.date(),
            "mean_load_mw": weekly_local.loc[week_start, "load_mw"],
            "mean_temperature_c": weekly_local.loc[week_start, "temperature_c"],
        }
        for label, week_start in selected_weeks.items()
    ]
).round(1)
"""
        ),
        markdown(
            """
**What do we observe?** Typical winter and summer weeks preserve the recurring within-day
cycle at very different levels. The coldest selected week has substantially higher demand,
while the warmest week remains well below winter levels despite a modest warm-weather rise.
These examples are selected by transparent rules rather than model errors.

The low annual level in 2020 is consistent with a major societal disruption, but unusual
periods are retained and no special event feature is proposed at this stage.
"""
        ),
        markdown("## Takeaways"),
        code(
            """
evidence_table = pd.DataFrame(
    [
        {
            "EDA finding": "Strong annual and seasonal variation",
            "Evidence": "Winter mean ≈66.0 GW; summer mean ≈43.7 GW; January highest, August lowest",
            "Possible modelling implication": "Test month/day-of-year seasonality and hour interactions",
            "Caveat": "Season co-moves with weather, holidays, and long-run changes",
        },
        {
            "EDA finding": "Season-specific intraday shape",
            "Evidence": "Mean minimum near 04:00; winter maximum near 19:00; warmer seasons around midday",
            "Possible modelling implication": "Test local hour, cyclic encoding, and hour × season",
            "Caveat": "Paris civil hours repeat or disappear at DST transitions",
        },
        {
            "EDA finding": "Distinct weekend profile",
            "Evidence": "Weekends average ≈5.9 GW below weekdays; largest profile gap near 08:00",
            "Possible modelling implication": "Test weekday/weekend and hour interactions",
            "Caveat": "Unconditional profiles still mix seasons and holidays",
        },
        {
            "EDA finding": "Public holidays have lower descriptive demand",
            "Evidence": "≈6.7 GW mean deficit after month × weekday × hour matching across 78 dates",
            "Possible modelling implication": "Test public-holiday indicator and possibly holiday identity",
            "Caveat": "Small per-holiday samples; not causal; residual confounding remains",
        },
        {
            "EDA finding": "School-holiday groups differ from a clean no-school reference",
            "Evidence": (
                f"Supported all-zone hours average {school_summary.loc['All zones', 'mean_deviation_mw'] / 1000:.1f} GW; "
                f"some-zone hours {school_summary.loc['Some zones', 'mean_deviation_mw'] / 1000:.1f} GW"
            ),
            "Possible modelling implication": "Test zone indicators only if temporal validation supports them",
            "Caveat": "Not causal; strict month matching lacks an August no-school reference",
        },
        {
            "EDA finding": "Nonlinear temperature-demand association",
            "Evidence": "Lowest binned mean near 19 °C; sharp cold-weather increase; modest hot-tail increase",
            "Possible modelling implication": "Test nonlinear temperature summaries once availability is defined",
            "Caveat": "Realized target-time weather is oracle-only operationally",
        },
        {
            "EDA finding": "Strong daily and weekly persistence",
            "Evidence": "Correlation ≈0.94 at 24h and ≈0.90 at 168h",
            "Possible modelling implication": "Evaluate previous-day and previous-week baselines first",
            "Caveat": "Lag availability depends on forecast origin and target horizon",
        },
        {
            "EDA finding": "Long-run level changes are visible",
            "Evidence": "Annual mean declines from ≈54.7 GW in 2017 to ≈49.7 GW in 2023; 2020 is unusually low",
            "Possible modelling implication": "Use expanding-window validation and monitor temporal stability",
            "Caveat": "No causal attribution or structural-break claim from descriptive plots alone",
        },
    ]
)
evidence_table
"""
        ),
        markdown(
            """
## 2024 holdout verification

No 2024 UTC target behaviour, load-temperature relationship, lag correlation, holiday
pattern, unusual demand event, or seasonal target structure was used in this notebook. The
development-frame assertions fail if a `ts_utc >= 2024-01-01 00:00 UTC` enters any
model-directed calculation.

## What remains unresolved before feature engineering

The EDA motivates hypotheses but does not freeze the forecasting information contract. The
project must still define forecast-origin semantics and cadence, load publication/revision
availability, weather publication lag, fold-boundary handling for 24-hour forecasts, and the
policy for finalized historical data vintages. Only then should candidate features be
implemented and evaluated temporally.
"""
        ),
    ]
    return notebook(cells)


def main() -> None:
    NOTEBOOK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    targets = {
        NOTEBOOK_DIRECTORY / "01_data_quality.ipynb": build_data_quality_notebook(),
        NOTEBOOK_DIRECTORY / "02_eda.ipynb": build_eda_notebook(),
    }
    for path, content in targets.items():
        nbf.write(content, path)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
