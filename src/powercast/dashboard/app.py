"""Run: streamlit run src/powercast/dashboard/app.py."""

import os

import httpx
import pandas as pd
import streamlit as st

from powercast.dashboard.charts import demand_chart, error_chart
from powercast.dashboard.experiments import render_experiments
from powercast.dashboard.workspaces import (
    historical_replay,
    live_forecasts,
    performance,
    system_health,
)

API_URL = os.environ.get("POWERCAST_API_URL", "http://127.0.0.1:8000").rstrip("/")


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


def number(value, suffix=""):
    return "Unavailable" if value is None else f"{value:,.1f}{suffix}"


def main():
    st.set_page_config(
        page_title="Powercast · Electricity control tower", page_icon="⚡", layout="wide"
    )
    st.markdown(
        "<style>.stMainBlockContainer{padding-top:2rem;padding-bottom:2rem}"
        "h1{font-size:2rem!important}h2{font-size:1.5rem!important}</style>",
        unsafe_allow_html=True,
    )
    st.markdown("**POWERCAST / ELECTRICITY INTELLIGENCE**")
    st.title("Electricity consumption control tower")
    pages = {
        "live": "Live forecasts",
        "replay": "Historical replay",
        "performance": "Model performance",
        "health": "System health",
        "archive": "Research and archive",
    }
    requested = st.query_params.get("page", "live")
    if "navigation" not in st.session_state:
        st.session_state.navigation = requested if requested in pages else "live"
    workspace = st.sidebar.radio("Workspace", list(pages), format_func=pages.get, key="navigation")
    st.query_params["page"] = workspace
    if workspace != "archive":
        {
            "live": live_forecasts,
            "replay": historical_replay,
            "performance": performance,
            "health": system_health,
        }[workspace](api)
        return
    st.info("Historical archive. These models do not generate the current live forecasts.")
    archive = st.sidebar.radio(
        "Archived workspace", ["Serving replay · Ridge", "Regional experiments"]
    )
    if archive == "Regional experiments":
        render_experiments(api)
        return
    if not api("GET", "/capabilities")["legacy_replay"]:
        st.warning("Legacy Ridge replay artifacts are unavailable. Live forecasts remain separate.")
        return
    render_ridge_replay()


def render_ridge_replay():
    st.caption("Historical replay · Île-de-France · 24 hourly forecasts · Regional Ridge")
    catalog = api("GET", "/catalog")
    health = api("GET", "/health/ready")
    origins = pd.to_datetime(catalog["origins"], utc=True)
    dates = sorted(set(origins.date))
    default = pd.Timestamp("2023-01-10").date()
    default = default if default in dates else dates[0]

    with st.sidebar:
        st.header("Forecast workspace")
        st.selectbox("Region", [catalog["region_name"]], disabled=True)
        date = st.date_input(
            "Forecast date (UTC)", value=default, min_value=dates[0], max_value=dates[-1]
        )
        hours = [o.isoformat() for o in origins if o.date() == date]
        if hours:
            origin = st.selectbox(
                "Forecast hour (UTC)",
                hours,
                format_func=lambda x: pd.Timestamp(x).strftime("%H:%M UTC"),
            )
            generate = st.button("Generate forecast", type="primary", width="stretch")
        else:
            st.warning("No usable origins on this date: required historical inputs are missing.")
            generate = False
            origin = None
        st.divider()
        show_actuals = st.toggle("Reveal actuals and errors", value=True)
        st.caption(
            "Actuals after issuance are shown only for retrospective review. "
            "They never enter the model."
        )
        st.success("API ready · historical data")
        st.caption("Model: Ridge · α = 100\n\nInputs: demand history + calendar")

    if generate or ("run" not in st.session_state and origin):
        with st.spinner("Generating and saving the 24-hour forecast…"):
            st.session_state.run = api(
                "POST",
                "/forecasts",
                json={"region_code": catalog["region_code"], "origin_ts_utc": origin},
            )
    overview, saved, methodology = st.tabs(
        ["Forecast explorer", "Saved runs & health", "How it works"]
    )
    with overview:
        if "run" not in st.session_state:
            st.info("Choose an available date to generate a forecast.")
        else:
            run = st.session_state.run
            prediction = pd.DataFrame(run["predictions"])
            peak = prediction.loc[prediction.prediction_mw.idxmax()]
            issued = pd.Timestamp(run["origin_ts_utc"])
            st.subheader(f"Forecast issued {issued:%d %b %Y · %H:%M UTC}")
            st.caption(
                f"{issued.tz_convert('Europe/Paris'):%H:%M %Z} in Paris · "
                f"Saved run {run['run_id'][:12]}"
            )
            if origin and pd.Timestamp(origin) != issued:
                st.info(
                    "The displayed run is unchanged. Select Generate forecast "
                    "to apply your new date and hour."
                )
            cards = st.columns(3)
            cards[0].metric("Forecast peak", number(float(peak.prediction_mw), " MW"))
            cards[1].metric(
                "Peak hour (UTC)", pd.Timestamp(peak.target_ts_utc).strftime("%d %b · %H:%M")
            )
            cards[2].metric("Forecast coverage", f"{len(prediction)} / 24 hours")
            st.plotly_chart(demand_chart(run, show_actuals), width="stretch", key="demand")
            st.caption(
                "48 hours of observed history → 24 forecast hours. Target h=1 begins "
                "one hour after issuance; no h=0 prediction is supplied."
            )
            if show_actuals:
                metrics = run["metrics"]
                st.subheader("How close was this forecast?")
                cards = st.columns(4)
                for card, label, key, suffix in zip(
                    cards,
                    ["MAE", "RMSE", "WAPE", "Bias"],
                    ["mae_mw", "rmse_mw", "wape_percent", "bias_mw"],
                    [" MW", " MW", "%", " MW"],
                    strict=True,
                ):
                    card.metric(label, number(metrics[key], suffix))
                st.caption(
                    f"This run only · {metrics['observed_hours']} / "
                    f"{metrics['expected_hours']} observed target hours · "
                    "Missing actuals are excluded, never imputed."
                )
                st.plotly_chart(error_chart(run), width="stretch", key="errors")
                st.caption(
                    "Positive error means overprediction; negative means underprediction. "
                    "These are individual errors, "
                    "not average error by horizon across the benchmark."
                )
            else:
                st.info(
                    "Actuals and accuracy are hidden. You are viewing the forecast as a prediction."
                )
            with st.expander("Hourly values & download"):
                columns = ["target_ts_utc", "horizon_hours", "prediction_mw"]
                if show_actuals:
                    columns += ["target_load_mw", "error_mw"]
                st.dataframe(prediction[columns], hide_index=True, width="stretch")
                st.download_button(
                    "Download displayed hours (CSV)",
                    prediction[columns].to_csv(index=False),
                    file_name=f"powercast-{issued:%Y%m%dT%H}-UTC.csv",
                    mime="text/csv",
                )
    with saved:
        st.subheader("Forecasts you can return to")
        runs = api("GET", "/runs")
        if runs:
            choices = {r["run_id"]: r for r in runs}
            selected = st.selectbox(
                "Saved forecast",
                list(choices),
                format_func=lambda x: (
                    f"{pd.Timestamp(choices[x]['origin_ts_utc']):%d %b %Y %H:%M UTC} · {x[:12]}"
                ),
            )
            if st.button("Open saved forecast"):
                st.session_state.run = api("GET", f"/runs/{selected}")
                st.rerun()
            st.dataframe(pd.DataFrame(runs), hide_index=True, width="stretch")
        else:
            st.info("No forecasts have been saved yet.")
        st.subheader("Service and data status")
        # Refresh after any forecast request so counters include the displayed run.
        health = api("GET", "/health/ready")
        a, b, c = st.columns(3)
        a.metric("API", health["status"].title())
        b.metric("Saved runs", health["saved_runs"])
        c.metric("Load age at replay origin", "1 hour")
        st.caption(
            "The one-hour age is the historical availability assumption, "
            "not a measurement of live RTE publication delay. "
            "This service loads a fixed snapshot at startup."
        )
        st.write(
            f"Replay catalogue: {len(origins):,} origins, "
            f"{origins.min():%d %b %Y} to {origins.max():%d %b %Y}."
        )
        st.write(
            "Snapshot prepared: "
            f"{pd.Timestamp(catalog['snapshot']['prepared_at_utc']):%d %b %Y %H:%M UTC}"
        )
        if health["recent_attempts"]:
            st.dataframe(pd.DataFrame(health["recent_attempts"]), hide_index=True, width="stretch")
        with st.expander("Model and source provenance"):
            st.json({key: value for key, value in catalog.items() if key != "origins"})
    with methodology:
        st.subheader("From a fitted model to a working service")
        st.markdown("""
**Prepared historical inputs → API → saved forecast → dashboard → retrospective scoring.**

The API loads 24 fitted Ridge pipelines, one per forecast horizon. Each pipeline includes
the scaler and encoder used during training. It reuses 168 hours of past demand and
known calendar features. There is no training when you click Generate forecast.

**Forecast origin** is the time the prediction is assumed to be issued. **Target time**
is the hour being predicted. The run's creation timestamp records when you replayed it today.

**MAE:** mean absolute error in MW. **RMSE:** gives large errors more weight.
**WAPE:** sum of absolute errors divided by sum of absolute actual demand, × 100.
**Bias:** average forecast minus actual. A zero bias can hide large cancelling errors.

These scores describe the selected 24-hour forecast, not the model's full development accuracy.
The model was selected using development data; this replay is not an untouched final test.

The baseline uses demand and calendar only. Weather remains a separately evaluated challenger.
Population is not a predictor. Historical definitive observations are a proxy for the
values available in real time. The original Ridge replay excludes 2024; the separate
Historical replay page reads frozen 2024 evidence.

**Try it:** hide actuals, inspect the predicted peak, then reveal actuals. Find the horizon
with the largest error and compare it with MAE. Change the date, generate a new run, and
reopen the first run from Saved runs to see why retaining forecasts matters.
""")


if __name__ == "__main__":
    main()
