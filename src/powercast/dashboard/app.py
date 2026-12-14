"""Powercast: next-24-hour electricity demand for France's regions.

Run: streamlit run src/powercast/dashboard/app.py (with the API on POWERCAST_API_URL).
"""

import os

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from powercast.dashboard import france_map as fmap
from powercast.serving.experiment_data import REGIONS

API_URL = os.environ.get("POWERCAST_API_URL", "http://127.0.0.1:8000").rstrip("/")
PARIS = "Europe/Paris"
INK, LIGHTGBM, CHRONOS, NAIVE = "#23364D", "#257de0", "#f47230", "#00b894"
NAMES = {
    "lightgbm": "LightGBM (deployed model)",
    "chronos2": "Chronos-2 (research benchmark)",
    "weekly_naive": "Same hour last week",
}


def api(method, path, **kwargs):
    try:
        response = httpx.request(method, API_URL + path, timeout=30, **kwargs)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", "Request failed")
        except ValueError:
            detail = "Request failed"
        st.error(f"Forecast service: {detail}")
    except httpx.RequestError:
        st.error("Cannot reach the forecast API. Start the API service, then retry.")
    st.button("Retry connection")
    st.stop()


def local(value):
    value = pd.to_datetime(value, utc=True)
    return value.dt.tz_convert(PARIS) if isinstance(value, pd.Series) else value.tz_convert(PARIS)


def when(value):
    return f"{local(value):%a %-d %b %Y, %H:%M}"


def ago(value):
    hours = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(value, utc=True)) / pd.Timedelta(hours=1)
    if hours < 1:
        return "less than an hour ago"
    if hours < 48:
        return f"{hours:.0f} hours ago"
    return f"{hours / 24:.0f} days ago"


def mw(value):
    return "—" if value is None or pd.isna(value) else f"{value:,.0f} MW"


def pct(value, digits=1):
    return "—" if value is None or pd.isna(value) else f"{value:.{digits}f} %"


def region_picker(column=st):
    return column.selectbox("Region", list(REGIONS), format_func=REGIONS.get, key="region")


def figure(height=420, y_title="Demand (MW)", dates=True):
    chart = go.Figure()
    chart.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(color=INK, size=13),
        yaxis_title=y_title,
    )
    chart.update_xaxes(showgrid=False, tickformat="%H:%M\n%a %d %b" if dates else None)
    chart.update_yaxes(gridcolor="#E7EDF2", tickformat=",")
    return chart


def line(chart, x, y, name, color, dash="solid"):
    chart.add_scatter(
        x=x,
        y=y,
        name=name,
        mode="lines",
        line=dict(color=color, width=2, dash=dash),
        connectgaps=False,
        hovertemplate="%{y:,.0f} MW",
    )


def band(chart, x, lower, upper, color, name):
    chart.add_scatter(x=x, y=upper, line=dict(width=0), hoverinfo="skip", showlegend=False)
    chart.add_scatter(
        x=x,
        y=lower,
        name=name,
        line=dict(width=0),
        fill="tonexty",
        fillcolor=color,
        customdata=upper,
        hovertemplate="%{y:,.0f} – %{customdata:,.0f} MW",
    )


# ---------------------------------------------------------------- Forecast


def select_region_from_map(key):
    code = fmap.clicked_region(st.session_state.get(key, {}).get("selection"))
    if code:
        st.session_state.region = code


def france_overview(rows, runs):
    """All 12 regions for one issue time: totals, a map and a ranked table."""
    frame = fmap.overview(rows, runs)
    times = frame.groupby("horizon_hours").target_ts_utc.first().pipe(local)
    st.subheader("All regions")
    controls = st.columns([3, 2])
    horizon = controls[0].select_slider(
        "Hour shown on the map",
        options=list(times.index),
        format_func=lambda h: f"{times[h]:%a %H:%M}",
        key="map_hour",
    )
    metric = controls[1].radio(
        "Colour regions by",
        [fmap.CHANGE, fmap.DEMAND],
        horizontal=True,
        key="map_metric",
        help="Raw demand mostly shows which regions are large. The change against the same "
        "hour last week shows where demand is unusually high or low.",
    )
    count = frame.region_code.nunique()
    totals = frame.groupby("horizon_hours").prediction_mw.agg(["sum", "count"])
    complete = totals.loc[totals["count"].eq(len(REGIONS)), "sum"]
    tiles = st.columns(3)
    tiles[0].metric(
        f"Total of the 12 regions, {times[horizon]:%a %H:%M}",
        mw(complete.get(horizon)),
        help="Sum of the 12 regional forecasts. Corse is not included, so this is slightly "
        "below RTE's national figure.",
    )
    if len(complete):
        peak = complete.idxmax()
        tiles[1].metric(f"Peak of the total, {times[peak]:%a %H:%M}", mw(complete[peak]))
    else:
        tiles[1].metric("Peak of the total", "—")
    tiles[2].metric("Regions forecast", f"{count} of {len(REGIONS)}")
    key = f"france_map_{st.session_state.get('region', '11')}"
    st.plotly_chart(
        fmap.france_map(frame, horizon, st.session_state.get("region", "11"), metric),
        width="stretch",
        key=key,
        on_select=lambda: select_region_from_map(key),
        selection_mode="points",
        config={"displayModeBar": False},
    )
    with st.expander(f"All regions at {times[horizon]:%a %H:%M}, ranked"):
        st.dataframe(
            fmap.ranking(frame, horizon, metric),
            hide_index=True,
            width="stretch",
            height=35 * (len(REGIONS) + 1) + 3,  # all 12 rows, no inner scrolling
            column_config={
                "Forecast (MW)": st.column_config.NumberColumn(format="localized"),
                "vs last week (%)": st.column_config.NumberColumn(format="%+.1f %%"),
            },
        )
    note = (
        "Blue: lower than the same hour last week; red: higher. Last week is not always a "
        "normal week (holidays, cold spells), so read this as change, not anomaly. "
        if metric == fmap.CHANGE
        else ""
    )
    st.caption(
        note + "Click a region's dot to show it in detail below. Grey means no data, never "
        "zero; overseas regions are not part of this forecast."
    )


def forecast_page():
    st.title("Electricity demand forecast")
    st.caption(
        "Expected hourly electricity demand for the next 24 hours in each region of "
        "mainland France. Times are French local time."
    )
    if not api("GET", "/capabilities")["live_storage"]:
        st.info(
            "No forecasts are stored on this machine yet. Start the live worker "
            "(see the README) to produce one every hour. Meanwhile, **Historical analysis** "
            "shows how the model performed on past days."
        )
        return
    listing = api("GET", "/live/history/origins", params={"limit": 168})
    origins = [row["origin"] for row in listing["origins"]]
    if not origins:
        st.info("No forecast has been issued yet. Start the live worker (see the README).")
        return
    left, _ = st.columns(2)
    issued = left.selectbox(
        "Forecast issued at",
        origins,
        format_func=lambda o: when(o) + (" · latest" if o == origins[0] else ""),
        help="Forecasts are issued every hour on the hour. Earlier ones stay unchanged.",
    )
    scheduled = pd.Timestamp(listing["scheduled_origin"])
    issued_at = pd.Timestamp(issued)
    if issued_at == scheduled:
        st.markdown(":green-badge[Live] Current forecast, issued this hour.")
    elif issued == origins[0]:
        reason = (
            "The live worker is running but has not issued this hour's forecast (it may have "
            "started after the hour, or inputs were incomplete; see System status)."
            if listing["worker_alive"]
            else "The live worker is not running, so no new forecasts are being produced."
        )
        st.markdown(":orange-badge[Not current] Showing the most recent available forecast.")
        st.warning(
            f"{reason} This forecast was issued {when(issued)} ({ago(issued)}). "
            f"The forecast for {when(scheduled)} is unavailable."
        )
    else:
        st.markdown(f":gray-badge[Earlier forecast] Issued {ago(issued)}.")

    view = api("GET", "/live/history/curve", params={"origin_ts_utc": issued})
    rows = pd.DataFrame(view["rows"])
    if not rows.empty:
        france_overview(rows, view["runs"])
        st.divider()
    region = region_picker(st.columns(2)[0])
    run = next((r for r in view["runs"] if r["region_code"] == region), None)
    if run is None or rows.empty:
        st.warning(
            f"No forecast was produced for {REGIONS[region]} at this time "
            "(its input data were incomplete). Choose another region or issue time."
        )
        return
    rows = rows.loc[rows.region_code.eq(region)].sort_values("target_ts_utc")
    rows["time"] = local(rows.target_ts_utc)
    for column in ["prediction_mw", "lower_mw", "upper_mw", "target_load_mw"]:
        rows[column] = pd.to_numeric(rows.get(column), errors="coerce")
    history = pd.DataFrame(run["history"], columns=["target_ts_utc", "target_load_mw"])
    history["time"] = local(history.target_ts_utc)
    history = history.loc[history.time >= local(issued) - pd.Timedelta(hours=48)]

    peak, low = rows.loc[rows.prediction_mw.idxmax()], rows.loc[rows.prediction_mw.idxmin()]
    st.subheader(REGIONS[region])
    st.markdown(
        f"Demand is expected to peak at **{mw(peak.prediction_mw)}** around "
        f"**{peak.time:%a %H:%M}** and to be lowest at **{mw(low.prediction_mw)}** around "
        f"**{low.time:%a %H:%M}**."
    )
    chart = figure()
    has_range = bool(rows[["lower_mw", "upper_mw"]].notna().all().all())
    if has_range:
        band(chart, rows.time, rows.lower_mw, rows.upper_mw, "rgba(37,125,224,.15)", "90 % range")
    actual = pd.concat(
        [history[["time", "target_load_mw"]], rows[["time", "target_load_mw"]]]
    ).sort_values("time")
    line(chart, actual.time, actual.target_load_mw, "Actual demand", INK)
    line(chart, rows.time, rows.prediction_mw, "Forecast", LIGHTGBM)
    chart.add_vline(x=local(issued), line=dict(color="#8795A6", dash="dot", width=1))
    chart.add_annotation(
        x=local(issued), y=1, yref="paper", text="Issued", showarrow=False, xanchor="left"
    )
    st.plotly_chart(chart, width="stretch")
    observed = int(rows.target_load_mw.notna().sum())
    if observed:
        actual_note = f"Actual demand is shown for {observed} of the 24 forecast hours so far."
    elif rows.time.max() > pd.Timestamp.now(tz=PARIS) - pd.Timedelta(hours=3):
        actual_note = "Actual demand for the forecast hours is not published yet."
    else:
        actual_note = "Actual demand for these hours was not recorded by the live system."
    if has_range:
        st.caption(
            "The shaded band is the range demand is expected to fall within 9 times out of 10, "
            "based on the model's recent errors. In autumn 2026 tests it held 84 % of the time, "
            "so read it as approximate. " + actual_note
        )
    else:
        st.caption(actual_note)
        st.info(
            "**No uncertainty range for this forecast.** The range is estimated from at least "
            "200 of the model's own errors over the previous 90 days, for each region and "
            "forecast hour. The live worker has not run long enough recently to collect them; "
            "the range returns after about nine days of continuous operation."
        )
    with st.expander("Hourly values"):
        table = pd.DataFrame(
            {
                "Time (Paris)": rows.time.dt.strftime("%a %d %b %H:%M"),
                "Forecast (MW)": rows.prediction_mw.round(0),
                "Low (MW)": rows.lower_mw.round(0),
                "High (MW)": rows.upper_mw.round(0),
                "Actual (MW)": rows.target_load_mw.round(0),
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button(
            "Download CSV",
            rows.drop(columns=["time"]).to_csv(index=False),
            file_name=f"powercast-{region}-{issued_at:%Y%m%dT%H%MZ}.csv",
            mime="text/csv",
        )
    st.caption(
        f"Model: LightGBM release {run['release_id'][:8]} · uses demand published up to "
        f"two hours before issue (latest hour used: {when(run['latest_load_hour_utc'])})."
    )


# ---------------------------------------------------------------- Historical analysis


def historical_page():
    st.title("Historical analysis")
    st.caption("How close were the forecasts to the demand that actually occurred?")
    if not api("GET", "/capabilities")["retrospective_forecasts"]:
        st.info(
            "Retrospective forecasts are not available on this machine. Regenerate them with "
            "`scripts/run_chronos2_benchmark.py` (see docs/chronos2_benchmark.md)."
        )
        return
    meta = api("GET", "/benchmark/summary")
    # The last target hour is midnight in Paris; the final full day is the one before it.
    first, last = ((local(t) - pd.Timedelta(hours=1)).date() for t in meta["forecast_period"])
    st.info(
        f"**Retrospective test, not live forecasts.** The deployed model was run after the "
        f"fact for every hour from {first:%-d %b} to {last:%-d %b %Y}, using only the data "
        "it would have had at the time. It never saw these actual values during training."
    )
    if meta["forecasts_are_sample"]:
        st.caption("Using the bundled sample: forecasts made 1 and 24 hours ahead only.")
    a, b, c = st.columns([1, 1.2, 1])
    region = region_picker(a)
    period = b.date_input(
        "Period",
        value=(max(first, last - pd.Timedelta(days=13)), last),
        min_value=first,
        max_value=last,
        format="DD/MM/YYYY",
    )
    horizons = meta["horizons_available"]
    horizon = c.select_slider(
        "Forecast made",
        horizons,
        value=24 if 24 in horizons else horizons[-1],
        format_func=lambda h: f"{h} hour{'s' if h > 1 else ''} ahead",
    )
    compare = st.toggle("Compare with Chronos-2 (research benchmark)")
    if len(period) != 2:
        st.info("Choose an end date.")
        return
    start = pd.Timestamp(period[0], tz=PARIS)
    end = pd.Timestamp(period[1], tz=PARIS) + pd.Timedelta(days=1)
    data = api(
        "GET",
        "/benchmark/series",
        params={
            "region_code": region,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "horizon_hours": horizon,
        },
    )
    rows = pd.DataFrame(data["rows"])
    if rows.empty:
        st.info("No forecasts in this period.")
        return
    rows["time"] = local(rows.target_ts_utc)
    score = data["scores"]["lightgbm"]
    st.markdown(
        f"In {REGIONS[region]}, forecasts made {horizon} hour{'s' if horizon > 1 else ''} "
        f"ahead were off by **{pct(score['wape_percent'])}** of demand on average "
        f"(about **{mw(score['mae_mw'])}** per hour) over this period."
    )
    chart = figure()
    band(
        chart,
        rows.time,
        rows.lightgbm_lower,
        rows.lightgbm_upper,
        "rgba(37,125,224,.15)",
        "LightGBM 90 % range",
    )
    line(chart, rows.time, rows.target_load_mw, "Actual demand", INK)
    line(chart, rows.time, rows.lightgbm, NAMES["lightgbm"], LIGHTGBM)
    if compare:
        line(chart, rows.time, rows.chronos2, NAMES["chronos2"], CHRONOS, dash="dash")
    st.plotly_chart(chart, width="stretch")
    models = ["lightgbm", "chronos2", "weekly_naive"] if compare else ["lightgbm", "weekly_naive"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Method": NAMES[m],
                    "Average error (WAPE)": pct(data["scores"][m]["wape_percent"], 2),
                    "Average error (MW)": mw(data["scores"][m]["mae_mw"]),
                    "Bias (MW)": mw(data["scores"][m]["bias_mw"]),
                    "Inside 90 % range": pct(
                        100 * data["scores"][m]["interval"]["coverage"]
                        if data["scores"][m].get("interval", {}).get("coverage") is not None
                        else None
                    ),
                }
                for m in models
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "WAPE: total absolute error divided by total actual demand. Bias above zero means "
        "the forecast was too high on average. Actual values from September onward are RTE "
        "real-time figures and may still be revised."
    )


# ---------------------------------------------------------------- Model comparison


def comparison_page():
    st.title("Model comparison")
    st.caption("How the forecasting methods compare on data none of them had seen.")
    meta = api("GET", "/benchmark/summary")
    summary, protected = meta["summary"], meta["protected_2024"]
    if summary is None:
        st.info("Benchmark results are not available on this installation.")
        return
    models = summary["models"]

    def recent(m):
        return pct(models[m]["equal_region_wape_percent"], 2)

    coverage = summary["intervals"]
    table = [
        {
            "Method": "LightGBM",
            "Status": "Deployed (issues the live forecasts)",
            "2024 test": pct(protected["lightgbm_wape_percent"], 2) if protected else "—",
            "Sep–Dec 2026": recent("lightgbm"),
            "Inside 90 % range (2026)": pct(100 * coverage["lightgbm"]["coverage"]),
        },
        {
            "Method": "Chronos-2",
            "Status": "Research benchmark, not deployed",
            "2024 test": "Not run",
            "Sep–Dec 2026": recent("chronos2"),
            "Inside 90 % range (2026)": pct(100 * coverage["chronos2"]["coverage"]),
        },
        {
            "Method": "Regional Ridge",
            "Status": "Earlier reference model",
            "2024 test": pct(protected["ridge_wape_percent"], 2) if protected else "—",
            "Sep–Dec 2026": "Not run",
            "Inside 90 % range (2026)": "—",
        },
        {
            "Method": "Same hour last week",
            "Status": "Simple baseline",
            "2024 test": "Not run",
            "Sep–Dec 2026": recent("weekly_naive"),
            "Inside 90 % range (2026)": "—",
        },
    ]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    ci = summary["paired_chronos2_minus_lightgbm"]
    st.markdown(
        "Scores are average forecast error (WAPE, lower is better), averaged over the 12 "
        "regions and all 24 forecast hours. "
        "**2024 test**: a protected year used once, after the model choice was frozen. "
        "**Sep–Dec 2026**: hourly forecasts from 11 Sep to 10 Dec 2026, after the deployed "
        "model's training cutoff (9 Sep 2026), produced retrospectively for every method "
        "with the same data rule."
    )
    st.markdown(
        f"Chronos-2 was more accurate than the deployed model in autumn 2026: the 95 % "
        f"confidence interval for the difference is {ci['lower_pp']:.2f} to "
        f"{ci['upper_pp']:.2f} percentage points. It is still a research result. Deploying "
        "it would require the same protocol as the current model: a frozen choice, a "
        "protected test period and a live trial."
    )

    st.subheader("Error by how far ahead the forecast is made")
    by_horizon = summary["horizon_wape_percent"]
    chart = figure(height=360, y_title="WAPE (%)", dates=False)
    for m, color in [("lightgbm", LIGHTGBM), ("chronos2", CHRONOS), ("weekly_naive", NAIVE)]:
        values = by_horizon[m]
        chart.add_scatter(
            x=[int(h) for h in values],
            y=list(values.values()),
            name=NAMES[m],
            mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=8),
            hovertemplate="%{y:.2f} %",
        )
    chart.update_xaxes(title="Hours ahead", dtick=2)
    chart.update_yaxes(tickformat=".1f", rangemode="tozero")
    st.plotly_chart(chart, width="stretch")
    st.caption("Sep–Dec 2026. All regions pooled (total error ÷ total demand at each horizon).")

    st.subheader("Error by region")
    regional = pd.DataFrame(summary["regional_wape_percent"]).rename(index=REGIONS)
    regional = regional.sort_values("lightgbm")
    chart = figure(height=460, y_title="", dates=False)
    for m, color in [("lightgbm", LIGHTGBM), ("chronos2", CHRONOS)]:
        chart.add_bar(
            y=regional.index,
            x=regional[m],
            name=NAMES[m],
            orientation="h",
            marker=dict(color=color, line=dict(color="white", width=2)),
            hovertemplate="%{x:.2f} %",
        )
    chart.update_layout(barmode="group", hovermode="y unified", bargap=0.3)
    chart.update_xaxes(title="WAPE (%)", showgrid=True, gridcolor="#E7EDF2")
    st.plotly_chart(chart, width="stretch")
    st.caption("Sep–Dec 2026, all 24 horizons.")

    monthly = meta["monthly_aggregate_wape_percent"]
    if monthly:
        st.subheader("Error by month")
        frame = pd.DataFrame(monthly)
        frame.index = [pd.Timestamp(m + "-01").strftime("%B %Y") for m in frame.index]
        chart = figure(height=320, y_title="WAPE (%)", dates=False)
        for m, color in [("lightgbm", LIGHTGBM), ("chronos2", CHRONOS)]:
            chart.add_bar(
                x=frame.index,
                y=frame[m],
                name=NAMES[m],
                marker=dict(color=color, line=dict(color="white", width=2)),
                hovertemplate="%{y:.2f} %",
            )
        chart.update_layout(barmode="group", bargap=0.3)
        st.plotly_chart(chart, width="stretch")
        st.caption(
            "All regions pooled, by target month. December covers 1–11 December only; "
            "demand rises and becomes harder to predict as winter starts."
        )
    st.caption(f"Results source: {meta['summary_source']}. Details: docs/chronos2_benchmark.md.")


# ---------------------------------------------------------------- About


ABOUT = """
### What this application does

It forecasts hourly electricity demand (in megawatts) for the 12 regions of mainland
France, for each of the next 24 hours. A new forecast is issued every hour.

### Data

- **Electricity demand**: RTE's open éCO2mix regional data, read from the ODRÉ platform.
  Recent values are real-time figures that RTE may later revise.
- **Calendar**: official French public holidays and school holidays.
- No weather data is used.

### Method

- The deployed model is **LightGBM** (gradient-boosted decision trees), with one model
  per forecast hour (1 to 24 hours ahead), shared across regions.
- It uses the time of day, day of week, season, holidays and recent demand. To mimic real
  publication delays, it only uses demand published **at least two hours** before the
  forecast is issued.
- The **90 % range** comes from the model's errors over the previous 90 days. It is an
  estimate, not a guarantee.
- The model was chosen on 2021–2023 data, tested once on the protected year 2024, and
  retrained on data up to 9 September 2026.

### Three kinds of forecast in this application

- **Live forecasts** (Forecast page): issued in real time by the running worker and never
  changed afterwards.
- **Earlier live forecasts** (Forecast page, *Forecast issued at*): the same forecasts,
  kept with the actual demand that followed.
- **Retrospective tests** (Historical analysis and Model comparison): models run after the
  fact on past dates, using only the data that would have been available at the time.

### Limitations

- This is a research and portfolio project, not an operational forecasting service.
- In autumn 2026, the 90 % range contained actual demand only 84 % of the time.
- Chronos-2, a pretrained model, was more accurate in autumn 2026 but has only been tested
  retrospectively on one season. It is not deployed.
- The live trial is incomplete: the worker only produces forecasts while it is running.
- Accuracy is lower in winter and around holidays, when demand changes fastest.

### Glossary

- **WAPE**: total absolute error divided by total actual demand. 4 % means the forecasts
  were off by 4 % of demand on average.
- **Hours ahead**: the time between issuing a forecast and the hour it predicts.
- **Bias**: average forecast minus actual; positive means forecasts were too high.
"""


def about_page():
    st.title("About")
    st.markdown(ABOUT)


# ---------------------------------------------------------------- System status


def status_page():
    st.title("System status")
    st.caption("Technical checks for maintainers.")
    caps = api("GET", "/capabilities")
    catalog = api("GET", "/live/catalog")
    release = catalog["active_release"]
    if release:
        st.markdown(
            f"**Active model**: LightGBM release `{release['release_id'][:12]}` · "
            f"status `{release['status']}` · trained on data to {when(release['fit_cutoff'])} "
            f"· packaged {when(release['created_at'])}"
        )
    else:
        st.error(f"No verified active model. {catalog.get('detail', '')}")
    if not caps["live_storage"]:
        st.warning("No live database on this machine. Start the worker to create one.")
    else:
        health = api("GET", "/live/health")
        if health["worker_alive"]:
            st.success(f"Live worker running · last heartbeat {when(health['worker_heartbeat'])}")
        else:
            beat = health["worker_heartbeat"]
            st.error(
                "Live worker not running"
                + (f" · last heartbeat {when(beat)} ({ago(beat)})" if beat else "")
            )
        audit = health["seven_day_evidence"]["prospective_audit"]
        st.write(
            f"Saved forecasts: {health['saved_forecasts']:,} (one per region per hour). "
            + (
                f"Seven-day live trial from {when(audit['start'])}: "
                f"{audit.get('successful_jobs', 0):,} of {audit.get('jobs_due_so_far', 0):,} "
                "scheduled forecasts succeeded."
                if audit.get("start")
                else "The seven-day live trial has not started."
            )
        )
        fresh = pd.DataFrame(health["freshness"])
        if len(fresh):
            st.subheader("Latest demand data")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Region": fresh.region.map(REGIONS),
                        "Latest hour (Paris)": local(fresh.latest_hour).dt.strftime(
                            "%a %d %b %H:%M"
                        ),
                        "Age (hours)": fresh.load_age_hours,
                        "Status": fresh.status,
                    }
                ),
                hide_index=True,
                width="stretch",
            )
        jobs = pd.DataFrame(health["recent_jobs"])
        if len(jobs):
            st.subheader("Recent scheduled jobs")
            st.dataframe(
                jobs.groupby("status").size().rename("Count").rename_axis("Status").reset_index(),
                hide_index=True,
            )
            st.caption(
                "`missed`: the worker was not running at that hour (forecasts are never "
                "backdated). `revision_fetch_failed` with 'no records' means RTE has not yet "
                "published consolidated data for the last 60 days."
            )
            with st.expander("Job log (latest 288)"):
                st.dataframe(jobs, hide_index=True, width="stretch")
    with st.expander("Service capabilities"):
        st.json(caps)
    if st.button("Refresh"):
        st.rerun()


def main():
    st.set_page_config(page_title="Powercast · French electricity demand", page_icon="⚡")
    # Keep the shared region choice when a page without the selector is shown.
    if "region" in st.session_state:
        st.session_state.region = st.session_state.region
    else:
        st.session_state.region = "11"
    page = st.navigation(
        {
            "": [
                st.Page(forecast_page, title="Forecast", default=True),
                st.Page(historical_page, title="Historical analysis", url_path="history"),
                st.Page(comparison_page, title="Model comparison", url_path="models"),
                st.Page(about_page, title="About", url_path="about"),
            ],
            "Technical": [st.Page(status_page, title="System status", url_path="status")],
        },
        position="top",
    )
    page.run()


if __name__ == "__main__":
    main()
