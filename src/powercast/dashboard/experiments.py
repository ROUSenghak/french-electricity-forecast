"""Shared-selection regional benchmark workspace."""

import pandas as pd
import streamlit as st

from powercast.dashboard.perspectives import render_3d, render_radar
from powercast.dashboard.regional_charts import (
    comparison_scores,
    error_heatmap,
    region_map,
    regional_series,
)
from powercast.serving.experiment_data import MODELS, REGIONS


def apply_selection(state, event, *, heatmap=False):
    """Callbacks update widget state before the next script run, never during rendering."""
    points = event.get("selection", {}).get("points", [])
    if not points:
        return
    data = points[-1].get("customdata", [])
    if not data or data[0] not in REGIONS:
        return
    state["experiment_region"] = data[0]
    if heatmap and len(data) > 1 and data[1] in range(1, 25):
        state["experiment_horizon"] = int(data[1])


def selected(key, heatmap=False):
    apply_selection(st.session_state, st.session_state[key], heatmap=heatmap)


def render_experiments(api):
    # Fetch errors are rendered by the shared API helper; only successful reads are cached.
    @st.cache_data(ttl=60, show_spinner=False)
    def catalog_data():
        return api("GET", "/experiments/catalog")

    @st.cache_data(ttl=60, max_entries=24, show_spinner=False)
    def forecast_data(origin, snapshot_id):
        return api("GET", "/experiments/forecast", params={"origin": origin})

    catalog = catalog_data()
    origins = pd.to_datetime(catalog["origins"], utc=True)
    dates = sorted(set(origins.date))
    with st.sidebar:
        st.header("Explore the benchmark")
        st.selectbox("Region", list(REGIONS), format_func=REGIONS.get, key="experiment_region")
        st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="experiment_model")
        default = pd.Timestamp("2023-01-10").date()
        date = st.date_input(
            "Origin date (UTC)",
            value=default if default in dates else dates[0],
            min_value=dates[0],
            max_value=dates[-1],
            key="experiment_date",
        )
        hours = [o.isoformat() for o in origins if o.date() == date]
        if not hours:
            st.info("No benchmark origins for this date.")
            return
        origin = st.selectbox(
            "Origin hour (UTC)",
            hours,
            key="experiment_origin",
            format_func=lambda x: pd.Timestamp(x).strftime("%H:%M UTC"),
        )
        st.divider()
        metric = st.selectbox(
            "Map colour", ["Forecast demand", "Observed demand", "Forecast error"]
        )
        comparisons = st.multiselect(
            "Compare curves", list(MODELS), default=["weekly_naive"], format_func=MODELS.get
        )
        st.caption(
            "2023 development evidence · 12 regions · 6 models\n\nNo live forecast is issued here."
        )

    payload = forecast_data(origin, catalog["snapshot_id"])
    if payload["snapshot_id"] != catalog["snapshot_id"]:
        st.warning("The experiment snapshot changed. Reload this page in one minute.")
        return
    frame = pd.DataFrame(payload["rows"])
    # Entirely unavailable origins arrive as JSON null columns, otherwise object-typed.
    frame[["target_load_mw", *MODELS]] = frame[["target_load_mw", *MODELS]].astype(float)
    for column in ["target_ts_utc", "origin_ts_utc"]:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    region, model = st.session_state.experiment_region, st.session_state.experiment_model
    issued = pd.Timestamp(origin)
    st.caption("REGIONAL EXPERIMENTS / HISTORICAL DEVELOPMENT BENCHMARK")
    st.subheader(f"{REGIONS[region]} · {issued:%d %b %Y, %H:%M UTC}")
    st.caption(
        "A connected view of where demand occurs, how it changes, and where the forecast misses."
    )
    horizon = st.slider(
        "Target hour after origin", 1, 24, value=1, key="experiment_horizon", format="+%dh"
    )
    target = issued + pd.Timedelta(hours=horizon)
    st.caption(
        f"Selected target: {target:%d %b %Y · %H:%M UTC} / "
        f"{target.tz_convert('Europe/Paris'):%H:%M %Z}"
    )
    row = frame.loc[frame.region_code.eq(region) & frame.horizon_hours.eq(horizon)].iloc[0]

    def value(v):
        return "Unavailable" if pd.isna(v) else f"{v:,.0f} MW"

    cards = st.columns(4)
    cards[0].metric("Forecast at target", value(row[model]))
    cards[1].metric("Observed at target", value(row.target_load_mw))
    cards[2].metric("Forecast − observed", value(row[model] - row.target_load_mw))
    matched = int(frame.loc[frame.region_code.eq(region), "common_eligible"].sum())
    cards[3].metric("Comparable hours", f"{matched} / 24")
    if matched == 0:
        st.info(
            "No comparable forecasts for this region and origin: required benchmark data "
            "are missing. Available observations remain visible. Choose another origin "
            "to compare models."
        )
    left, right = st.columns([1, 1.55], gap="large")
    with left:
        st.markdown(f"**Where · {metric.lower()}**")
        st.plotly_chart(
            region_map(frame, catalog["map"], model, horizon, region, metric),
            key="experiment_map",
            on_select=lambda: selected("experiment_map"),
            selection_mode="points",
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            "Click a numbered region marker (touch: tap twice). Grey = unavailable. "
            "Corse has no benchmark data; "
            "overseas regions are outside this view. Colour limits stay fixed across all 24 hours."
        )
    with right:
        st.markdown("**When · observation and forecast**")
        st.plotly_chart(
            regional_series(frame, region, model, horizon, comparisons),
            key="experiment_series",
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            "The vertical line follows the selected target hour. Gaps are preserved. "
            "Forecast curves use the common eligible rows shared by all six models."
        )

    st.markdown("**Where does the model miss?**")
    st.plotly_chart(
        error_heatmap(frame, model, region, horizon),
        key="experiment_heatmap",
        on_select=lambda: selected("experiment_heatmap", True),
        selection_mode="points",
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption(
        "Click a cell centre (touch: tap twice) to select its region and hour. "
        "Blue = underprediction; orange = "
        "overprediction; pale = close to observed; grey = unavailable. These are individual "
        "errors for one origin, not average errors across the full benchmark."
    )
    scope = (
        "Historical 2023 benchmark · one-hour input allowance · "
        f"origin {issued:%Y-%m-%d %H:%M} UTC "
        "· horizons +1 through +24"
    )
    render_3d(frame, model, region, key="historical", scope=scope)
    ordered_models = dict.fromkeys([model, "weekly_naive", *MODELS])
    render_radar(
        frame,
        {name: MODELS[name] for name in ordered_models},
        "common_eligible",
        key="historical",
        scope=scope,
    )
    with st.expander("Model evidence · scores, hourly values and download"):
        st.write("All six models on the same eligible hours for this region and origin.")
        st.dataframe(comparison_scores(frame, region), hide_index=True, width="stretch")
        st.caption(
            "MAE: mean absolute error. RMSE: gives large misses more weight. WAPE: total "
            "absolute error ÷ total absolute observed demand × 100. Bias: mean signed error. "
            "This 24-hour slice cannot establish which model is best overall."
        )
        exported = frame.loc[frame.region_code.eq(region)].copy()
        exported["selected_model"] = model
        exported["prediction_mw"] = exported[model]
        exported["error_mw"] = exported[model] - exported.target_load_mw
        st.dataframe(exported, hide_index=True, width="stretch")
        st.download_button(
            "Download regional comparison (CSV)",
            exported.to_csv(index=False),
            f"powercast-experiment-{region}-{issued:%Y%m%dT%H}-UTC.csv",
            "text/csv",
        )
    with st.expander("Sources and how to read this view"):
        st.markdown("""
**Source → prepared snapshot → API → shared selections → linked charts.**

These are existing predictions from the 2023 validation fold of the six-model classical
benchmark, using RTE regional demand. They are development evidence, not a final holdout
or live operational forecasts. The separate **Serving replay** workspace runs the fitted
Île-de-France Regional Ridge model and saves its results.

The map joins IGN region boundaries to predictions by INSEE region code. Boundaries are
the 2024 administrative edition, projected in Lambert-93 and simplified for display;
this does not introduce 2024 consumption data. Shapes show location, not demand per area.

Forecast origin is the assumed issuance hour; target is origin plus the selected elapsed
hours. UTC avoids daylight-saving ambiguity; the target also shows Paris local time.
Common eligibility excludes rows with missing inputs, observations or model predictions.
Unavailable values are never converted to zero. The weather challenger uses historical,
lagged weather; it does not receive future observed weather.

**Try it:** select SARIMA, click a region, then move from +1h to +24h. Compare its curves
with Regional Ridge. Click the darkest error cell and explain whether demand was over-
or underpredicted. Change the origin before making any conclusion about model quality.
""")
        st.json({k: v for k, v in catalog.items() if k not in {"map", "origins", "days"}})
