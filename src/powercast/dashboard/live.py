"""Linked regional live workspace and clearly separated v2 research evidence."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from powercast.dashboard.charts import ACTUAL, FORECAST, style
from powercast.dashboard.perspectives import render_3d, render_radar
from powercast.dashboard.regional_charts import region_map
from powercast.serving.experiment_data import REGIONS


def forecast_figure(frame):
    figure = go.Figure()
    if {"lower_mw", "upper_mw"}.issubset(frame.columns):
        figure.add_trace(
            go.Scatter(
                x=frame.target_ts_utc,
                y=frame.upper_mw,
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        figure.add_trace(
            go.Scatter(
                x=frame.target_ts_utc,
                y=frame.lower_mw,
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(19,134,145,.18)",
                name="Nominal 90% interval",
                connectgaps=False,
            )
        )
    figure.add_trace(
        go.Scatter(
            x=frame.target_ts_utc,
            y=frame.prediction_mw,
            line=dict(color=FORECAST),
            name="Issued forecast",
            connectgaps=False,
        )
    )
    if "target_load_mw" in frame and frame.target_load_mw.notna().any():
        figure.add_trace(
            go.Scatter(
                x=frame.target_ts_utc,
                y=frame.target_load_mw,
                line=dict(color=ACTUAL),
                name="Observed demand",
                connectgaps=False,
            )
        )
    figure.update_layout(
        yaxis_title="Mean hourly demand · MW",
        xaxis_title="Target hour · UTC",
        hovermode="x unified",
        height=420,
    )
    return style(figure, "Mean hourly demand · MW")


def select_region():
    return st.sidebar.selectbox(
        "Region", list(REGIONS), format_func=lambda x: REGIONS[x], key="v2_region"
    )


def linked_map(api, frame, region, horizon, key):
    geography = api("GET", "/live/geography")
    figure = region_map(frame, geography, "prediction_mw", horizon, region, "Forecast demand")
    figure.update_layout(selectionrevision=region)

    def selected():
        # Only a new browser selection may change the region. Ordinary reruns
        # must not consume a persistent old event after a dropdown change.
        points = st.session_state[key]["selection"]["points"]
        for point in points:
            custom = point.get("customdata")
            if custom and str(custom[0]) in REGIONS:
                st.session_state.v2_region_next = str(custom[0])
                break

    st.plotly_chart(figure, width="stretch", on_select=selected, selection_mode="points", key=key)


def render_live(api):
    if "v2_region_next" in st.session_state:
        st.session_state.v2_region = st.session_state.pop("v2_region_next")
    region = select_region()
    st.caption("Live shadow pilot · 12 regions · demand available through origin − 2 hours")
    catalogue = api("GET", "/live/catalog")
    health = api("GET", "/live/health")
    release = catalogue["active_release"]
    if release:
        st.caption(f"Release {release['release_id']} · {release['status']}")
    else:
        st.info("The scientific release is still being prepared. No verified model is active yet.")
    evidence = health["seven_day_evidence"]
    columns = st.columns(3)
    columns[0].metric("Saved regional forecasts", health["saved_forecasts"])
    columns[1].metric("Pilot window elapsed", f"{evidence['elapsed_days']:.2f} / 7")
    coverage = evidence["availability"]
    columns[2].metric(
        "Scheduled jobs · due so far", f"{100 * coverage:.1f}%" if coverage is not None else "—"
    )
    st.caption(
        "The seven-day denominator is 12 regions × 24 origins × 7 days. "
        "A partial startup week remains partial. "
        "This does not establish seasonal forecast reliability."
    )
    horizon = st.sidebar.slider("Forecast horizon · hours", 1, 24, 1, key="live_horizon")
    if st.sidebar.button("Refresh live status", width="stretch"):
        st.rerun()
    runs = api("GET", "/live/forecasts/latest")
    if runs:
        latest = max(r["origin_ts_utc"] for r in runs)
        same_origin = [r for r in runs if r["origin_ts_utc"] == latest]
        points = pd.DataFrame([p for r in same_origin for p in r["predictions"]])
        left, right = st.columns([1, 1.5])
        with left:
            linked_map(api, points, region, horizon, "live_map")
        with right:
            selected = next((r for r in same_origin if r["region_code"] == region), None)
            if selected:
                frame = points.loc[points.region_code.eq(region)].sort_values("horizon_hours")
                evaluated = pd.DataFrame(
                    api("GET", f"/live/forecasts/{selected['run_id']}/evaluations")
                )
                if len(evaluated):
                    actual = evaluated.sort_values("actual_retrieved").drop_duplicates(
                        "target", keep="last"
                    )
                    frame["target_ts_utc"] = pd.to_datetime(frame.target_ts_utc, utc=True)
                    actual["target"] = pd.to_datetime(actual.target, utc=True)
                    frame["target_load_mw"] = frame.target_ts_utc.map(
                        actual.set_index("target").actual
                    )
                st.plotly_chart(forecast_figure(frame), width="stretch")
                st.caption(
                    f"Issued {selected['issued_at']} · origin {latest} · "
                    f"latest input {selected['latest_load_hour_utc']}"
                )
                st.download_button(
                    "Download immutable forecast",
                    data=pd.DataFrame(selected["predictions"]).to_csv(index=False),
                    file_name=f"{selected['run_id']}.csv",
                )
            else:
                st.warning(
                    "This region has no successful forecast at the latest origin. "
                    "Inspect its job status below."
                )
        render_3d(
            points,
            "prediction_mw",
            region,
            key="live",
            scope=f"Live shadow · origin {latest} · issued forecasts · horizons +1 through +24",
            observations=False,
        )
    st.subheader("Source freshness and job status")
    st.dataframe(pd.DataFrame(health["freshness"]), width="stretch", hide_index=True)
    jobs = pd.DataFrame(health["recent_jobs"])
    if len(jobs):
        st.dataframe(
            jobs.loc[jobs.region.isin([region, "source"])], width="stretch", hide_index=True
        )
    st.caption(f"Worker heartbeat: {health['worker_heartbeat'] or 'not started'}")


def render_release_research(api, stage=None):
    st.caption("Regional v2 research · two-hour availability · all regions weighted equally")
    catalog = api("GET", "/live/research/catalog")
    mode = stage or st.sidebar.radio(
        "Evidence stage", ["Development 2021–2023", "Final evaluation 2024"]
    )
    final = mode == "Final evaluation 2024"
    if final:
        if not catalog["final_evaluation"]:
            failure = catalog.get("final_preflight_failure")
            if catalog.get("amendment"):
                current = catalog.get("current_status", {})
                st.info(current.get("status", "Amended final evaluation pending"))
                st.caption("Original freeze and failed attempt preserved. No final score yet.")
                if current.get("fit_progress"):
                    st.json(current["fit_progress"], expanded=False)
                with st.expander("Data audit and source-quality amendment"):
                    st.json(current.get("data_audit"))
                    st.json(catalog["amendment"])
            elif failure:
                st.error("Final evaluation stopped at source validation. No final scores exist.")
                st.write(failure["reason"])
                st.caption("The frozen method is preserved. Operational release remains pending.")
            elif catalog.get("frozen"):
                st.info("The method is frozen. Final evaluation has not completed.")
            else:
                st.info("2024 remains protected until the complete method is frozen and evaluated.")
            return
        decision = catalog["final_evaluation"]
        st.json(decision, expanded=False)
        candidate = decision["selected"]
        year = 2024
    else:
        year = st.sidebar.selectbox("Development curve year", [2021, 2022, 2023], index=2)
        search = api("GET", "/live/research/search")
        status = search.get("study_status", {})
        state = status.get("state", "unknown")
        if state in {"interrupted", "failed"}:
            st.warning(
                f"Pipeline stage {status.get('stage', 'unknown')} stopped or was interrupted. "
                "Completed development results remain available."
            )
        elif state == "running":
            st.caption(
                f"Active training process · heartbeat {status.get('heartbeat_at', 'pending')} "
                f"· trial {status.get('trial', 'pending')} "
                f"· horizon {status.get('horizon', 'pending')}"
            )
        st.caption(
            f"Development evidence: {search.get('development_status', 'report_pending')}. "
            "Development comparisons are exploratory; final evaluation is separate."
        )
        progress = pd.DataFrame(search["lightgbm_progress"])
        if len(progress):
            completed = int(progress.state.eq("COMPLETE").sum())
            st.progress(completed / 40, text=f"LightGBM study: {completed} of 40 trials complete")
            with st.expander("Training progress"):
                st.dataframe(progress, width="stretch", hide_index=True)
        ridge = pd.DataFrame(search["ridge"])
        if len(ridge):
            st.plotly_chart(
                px.line(
                    ridge,
                    x="alpha",
                    y="screening_wape",
                    color="family",
                    log_x=True,
                    markers=True,
                    labels={"screening_wape": "Mean regional/year WAPE · %"},
                    title="Ridge parameter evidence · 2021–2023 · horizons 1, 4, 12, 24",
                ),
                width="stretch",
            )
        tree = pd.DataFrame(search["lightgbm"])
        if len(tree):
            st.plotly_chart(
                px.scatter(
                    tree,
                    x="number",
                    y="value",
                    color="params_num_leaves",
                    title="Seeded LightGBM study · screening score",
                ),
                width="stretch",
            )
        comparisons = pd.DataFrame(search["comparisons"])
        if len(comparisons):
            st.plotly_chart(
                px.bar(
                    comparisons,
                    x="name",
                    y="primary_wape_percent",
                    title="Complete 24-horizon development comparison",
                ),
                width="stretch",
            )
            paired = comparisons.copy()
            paired["lower"] = paired.paired_95_ci.map(lambda x: x["lower_pp"])
            paired["upper"] = paired.paired_95_ci.map(lambda x: x["upper_pp"])
            paired["mid"] = (paired.lower + paired.upper) / 2
            paired["half"] = (paired.upper - paired.lower) / 2
            plot = px.scatter(
                paired,
                x="mid",
                y="name",
                error_x="half",
                title="Paired seven-day bootstrap · candidate minus regional Ridge",
                labels={"mid": "WAPE difference · percentage points"},
            )
            plot.add_vline(x=0, line_dash="dash")
            st.plotly_chart(plot, width="stretch")
        candidates = [c["name"] for c in catalog["candidates"]]
        if not candidates:
            st.info("No completed candidate is available yet. Check the study status above.")
            return
        candidate = st.sidebar.selectbox("Completed candidate", candidates)
    if "v2_region_next" in st.session_state:
        st.session_state.v2_region = st.session_state.pop("v2_region_next")
    region = select_region()
    day = st.sidebar.date_input(
        "Origin date · UTC",
        value=pd.Timestamp(f"{year}-01-10").date(),
        min_value=pd.Timestamp(f"{year}-01-01").date(),
        max_value=pd.Timestamp(f"{year}-12-30").date(),
        key=f"v2_date_{year}",
    )
    hour = st.sidebar.slider("Origin hour · UTC", 0, 23, 0)
    horizon = st.sidebar.slider("Map horizon", 1, 24, 1)
    issue = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=hour)
    points = pd.DataFrame(
        api(
            "GET",
            "/live/research/curve",
            params={"candidate": candidate, "year": year, "origin_ts_utc": issue.isoformat()},
        )
    )
    if len(points):
        left, right = st.columns([1, 1.5])
        with left:
            linked_map(api, points, region, horizon, "research_v2_map")
        with right:
            selected = points.loc[points.region_code.eq(region)].sort_values("horizon_hours")
            st.plotly_chart(forecast_figure(selected), width="stretch")
            selected = selected.assign(residual_mw=lambda f: f.prediction_mw - f.target_load_mw)
            st.plotly_chart(
                px.bar(
                    selected,
                    x="horizon_hours",
                    y="residual_mw",
                    title="Signed residuals for this issued curve",
                ),
                width="stretch",
            )
        scope = (
            f"{'Final evaluation' if final else 'Development'} · {candidate} · "
            f"origin {issue:%Y-%m-%d %H:%M} UTC · two-hour input allowance · "
            "horizons +1 through +24"
        )
        render_3d(points, "prediction_mw", region, key="v2", scope=scope)
        render_radar(points, {"prediction_mw": candidate}, "eligible", key="v2", scope=scope)
    dimension = st.selectbox(
        "Error breakdown", ["horizon_hours", "region_code", "season", "week", "year"]
    )
    diagnostic = pd.DataFrame(
        api(
            "GET",
            "/live/research/diagnostics",
            params={"candidate": candidate, "dimension": dimension, "final": final},
        )
    )
    if len(diagnostic):
        st.plotly_chart(
            px.bar(
                diagnostic,
                x=dimension,
                y="wape_percent",
                title="Error on the fixed eligible cohort",
            ),
            width="stretch",
        )
        st.dataframe(diagnostic, width="stretch", hide_index=True)
    residual = pd.DataFrame(
        api(
            "GET",
            "/live/research/distribution",
            params={"candidate": candidate, "kind": "residual_quantiles", "final": final},
        )
    )
    if len(residual):
        regional = residual.loc[residual.region_code.eq(region)]
        st.plotly_chart(
            px.line(
                regional,
                x="horizon_hours",
                y="residual_mw",
                color="quantile",
                title="Residual distribution by horizon · selected region",
            ),
            width="stretch",
        )
    correlation = pd.DataFrame(
        api(
            "GET",
            "/live/research/distribution",
            params={"candidate": candidate, "kind": "residual_autocorrelation", "final": final},
        )
    )
    if len(correlation):
        st.plotly_chart(
            px.bar(
                correlation.loc[correlation.region_code.eq(region)],
                x="lag_hours",
                y="correlation",
                title="Residual autocorrelation · horizon 1",
            ),
            width="stretch",
        )
    if final:
        intervals = pd.DataFrame(
            api(
                "GET",
                "/live/research/distribution",
                params={
                    "candidate": candidate,
                    "kind": "intervals_by_horizon_hours",
                    "final": True,
                },
            )
        )
        if len(intervals):
            chart = px.bar(
                intervals,
                x="horizon_hours",
                y="coverage",
                title="Nominal 90% interval coverage by horizon",
            )
            chart.add_hline(y=0.9, line_dash="dash")
            chart.add_hrect(y0=0.85, y1=0.95, fillcolor="green", opacity=0.1, line_width=0)
            st.plotly_chart(chart, width="stretch")
            st.dataframe(intervals, width="stretch", hide_index=True)
