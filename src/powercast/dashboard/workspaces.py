"""Consolidated user workspaces: live, saved replay, performance and health."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from powercast.api.exploration import model_name
from powercast.dashboard.live import (
    forecast_figure,
    linked_map,
    render_release_research,
    select_region,
)
from powercast.dashboard.perspectives import render_3d, render_radar
from powercast.serving.experiment_data import REGIONS
from powercast.v2.metrics import point_scores


def fmt(value, suffix="", digits=2):
    return "—" if value is None or pd.isna(value) else f"{value:,.{digits}f}{suffix}"


def context(title, identity, detail):
    st.subheader(title)
    st.caption(detail)
    st.caption(f"Identity · {identity[:12]}")


def metrics_cards(scores, primary=None):
    if not scores:
        st.info("Waiting for eligible actual observations. No accuracy score is available yet.")
        return
    coverage = scores.get("forecast_coverage")
    coverage_text = fmt(coverage * 100 if coverage is not None else None, "%")
    cards = st.columns(4)
    entries = [
        (
            "Mean regional WAPE" if primary is not None else "Aggregate WAPE",
            primary if primary is not None else scores.get("wape_percent"),
            "%",
        ),
        ("MAE", scores.get("mae_mw"), " MW"),
        ("RMSE", scores.get("rmse_mw"), " MW"),
        ("Signed bias", scores.get("bias_mw"), " MW"),
    ]
    for card, (label, value, unit) in zip(cards, entries, strict=True):
        card.metric(label, fmt(value, unit))
    st.caption(
        f"{scores.get('eligible', 0):,} eligible forecast instances / "
        f"{scores.get('expected', 0):,} stored points · "
        f"Forecast coverage on eligible inputs: {coverage_text}."
    )


def region_controls():
    if "v2_region_next" in st.session_state:
        st.session_state.v2_region = st.session_state.pop("v2_region_next")
    region = select_region()
    horizon = st.sidebar.slider("Forecast horizon · hours", 1, 24, 1, key="tower_horizon")
    zone = st.sidebar.selectbox("Display timezone", ["UTC", "Europe/Paris"])
    return region, horizon, zone


def curve_view(api, points, region, horizon, zone, key, *, historical=False):
    actuals = st.toggle("Show actual demand", value=True, key=f"{key}_actuals")
    bands = st.toggle("Show uncertainty bands", value=True, key=f"{key}_bands")
    caps = api("GET", "/capabilities")
    left, right = st.columns([1, 1.5])
    with left:
        if caps["geography"]:
            linked_map(api, points, region, horizon, f"{key}_map")
        else:
            st.warning("Regional map unavailable. Forecast curves and values remain available.")
            table = points.loc[points.horizon_hours.eq(horizon), ["region_code", "prediction_mw"]]
            st.dataframe(table, hide_index=True, width="stretch")
    with right:
        frame = points.loc[points.region_code.eq(region)].sort_values("horizon_hours").copy()
        if frame.empty:
            st.warning("No saved forecast for this region at the selected origin.")
            return
        display = frame.copy()
        if not actuals:
            display = display.drop(columns=["target_load_mw"], errors="ignore")
        if not bands:
            display = display.drop(columns=["lower_mw", "upper_mw"], errors="ignore")
        display["target_ts_utc"] = pd.to_datetime(display.target_ts_utc, utc=True).dt.tz_convert(
            zone
        )
        figure = forecast_figure(display)
        if "reference_mw" in display:
            figure.add_trace(
                go.Scatter(
                    x=display.target_ts_utc,
                    y=display.reference_mw,
                    name="Regional Ridge · reference",
                    line=dict(dash="dot", color="#A06B20"),
                    connectgaps=False,
                )
            )
        figure.update_layout(xaxis_title=f"Target hour · {zone}")
        st.plotly_chart(figure, width="stretch", key=f"{key}_curve")
        if bands and ("lower_mw" not in frame or frame.lower_mw.isna().any()):
            st.info(
                "Some uncertainty bands are unavailable; at least 200 eligible past "
                "residuals are required."
            )
        if actuals:
            frame["target_load_mw"] = pd.to_numeric(frame.get("target_load_mw"), errors="coerce")
            if frame.target_load_mw.notna().any():
                metrics_cards(point_scores(frame))
                error = frame.assign(error_mw=frame.prediction_mw - frame.target_load_mw)
                st.plotly_chart(
                    px.bar(
                        error, x="horizon_hours", y="error_mw", title="Forecast minus actual · MW"
                    ),
                    width="stretch",
                )
                st.caption(
                    "Selected curve only. Positive residuals mean overprediction; "
                    "missing actuals are not filled."
                )
            else:
                st.info("Waiting for actuals for this curve; live accuracy is not available yet.")
    export = points.copy()
    if not actuals:
        export = export.drop(
            columns=[
                "target_load_mw",
                "actual_retrieved",
                "eligible",
                "source_status",
                "source_kind",
            ],
            errors="ignore",
        )
    if not bands:
        export = export.drop(columns=["lower_mw", "upper_mw"], errors="ignore")
    with st.expander("Hourly values and export"):
        st.dataframe(export.loc[export.region_code.eq(region)], hide_index=True, width="stretch")
        st.download_button(
            "Download displayed forecast data",
            export.to_csv(index=False),
            file_name=f"{key}-{region}.csv",
            mime="text/csv",
            key=f"{key}_csv",
        )
    with st.expander("Additional perspectives · 3D and radar"):
        visual = points.copy()
        if not actuals:
            visual = visual.drop(columns=["target_load_mw"], errors="ignore")
        render_3d(
            visual,
            "prediction_mw",
            region,
            key=key,
            scope=f"{key} · one saved origin · MW",
            observations=actuals,
        )
        if historical and actuals:
            models = {"prediction_mw": "LightGBM"}
            if "reference_mw" in points:
                models["reference_mw"] = "Regional Ridge"
            render_radar(
                points,
                models,
                "eligible",
                key=key,
                scope="Selected saved curve · identical region/origin/horizon keys",
            )


def live_forecasts(api):
    region, horizon, zone = region_controls()
    catalog = api("GET", "/live/catalog")
    release = catalog["active_release"]
    if not release:
        st.warning("No verified live model is available. Historical replay remains separate.")
        st.caption(catalog.get("detail", "Inspect System health for the release status."))
        return
    context(
        f"{model_name(release['specification'])} · live shadow forecasts",
        release["release_id"],
        f"{REGIONS[region]} · 12 regions · horizons +1 to +24 · mean demand in MW · "
        f"demand available through origin − 2h",
    )
    follow = st.sidebar.toggle("Follow latest scheduled origin", value=True)
    if st.sidebar.button("Refresh forecasts", width="stretch"):
        st.rerun()
    now = pd.Timestamp.now(tz="UTC")
    if follow:
        issue = now.floor("h").isoformat()
    else:
        day = st.sidebar.date_input(
            "Saved forecast day · UTC", value=now.date(), max_value=now.date()
        )
        before = (pd.Timestamp(day, tz="UTC") + pd.Timedelta(days=1)).isoformat()
        history = api("GET", "/live/history/origins", params={"limit": 24, "before": before})
        choices = [
            r["origin"] for r in history["origins"] if pd.Timestamp(r["origin"]).date() == day
        ]
        if not choices:
            st.info(
                "No saved forecasts on this date. Select another day or follow the latest origin."
            )
            return
        issue = st.sidebar.selectbox("Saved origin · UTC", choices, key=f"saved_origin_{day}")
    vintage = st.sidebar.selectbox(
        "Actual observation vintage",
        ["latest", "first"],
        format_func=lambda v: (
            "Latest available revision" if v == "latest" else "First available observation"
        ),
    )
    view = api("GET", "/live/history/curve", params={"origin_ts_utc": issue, "vintage": vintage})
    st.caption(
        f"Origin {issue} · refreshed {view['checked_at']} · actuals: {vintage} available vintage"
    )
    if view["missing_regions"]:
        st.warning(
            "No forecast saved at this origin for: "
            + ", ".join(REGIONS[r] for r in view["missing_regions"])
            + ". Older forecasts are available in saved history."
        )
    if not view["rows"]:
        st.info(
            "No forecasts at this scheduled origin yet. Check System health for "
            "pending or failed jobs."
        )
        return
    selected = next((r for r in view["runs"] if r["region_code"] == region), None)
    if selected:
        st.caption(
            f"Saved forecast release {selected['release_id'][:12]} · issued "
            f"{selected.get('issued_at', 'unknown')} · latest input "
            f"{selected.get('latest_load_hour_utc', 'unknown')}"
        )
        if selected["release_id"] != release["release_id"]:
            st.warning(
                "This saved forecast belongs to an earlier release, not the currently active model."
            )
    points = pd.DataFrame(view["rows"])
    curve_view(api, points, region, horizon, zone, "live")
    st.caption(
        "Actuals arrive later and may be revised. Issued forecasts and their "
        "intervals never change."
    )
    with st.expander("Model and forecast provenance"):
        st.json(release)
        if selected:
            st.json({k: v for k, v in selected.items() if k != "predictions"})


def historical_replay(api):
    if not api("GET", "/capabilities")["final_evidence"]:
        st.info("Frozen final-evaluation evidence is not available on this installation.")
        return
    catalog = api("GET", "/evidence/final/catalog")
    region, horizon, zone = region_controls()
    entries = catalog["origins"]
    if not entries:
        st.info("No saved final forecast origins.")
        return
    days = sorted({pd.Timestamp(r["origin_ts_utc"]).date() for r in entries})
    preferred = pd.Timestamp("2024-01-10").date()
    day = st.sidebar.date_input(
        "Saved origin date · UTC",
        value=preferred if preferred in days else days[0],
        min_value=days[0],
        max_value=days[-1],
        key="final_day",
    )
    choices = [
        r["origin_ts_utc"] for r in entries if pd.Timestamp(r["origin_ts_utc"]).date() == day
    ]
    if not choices:
        st.info("No saved origins on this date.")
        return
    issue = st.sidebar.selectbox(
        "Origin hour · UTC",
        choices,
        format_func=lambda x: pd.Timestamp(x).strftime("%H:%M UTC"),
        key=f"final_hour_{day}",
    )
    compare = st.sidebar.toggle("Compare Regional Ridge", value=False)
    view = api("GET", "/evidence/final/curve", params={"origin_ts_utc": issue, "role": "chosen"})
    name = catalog["model"].replace("lightgbm", "LightGBM").replace("_", " ")
    context(
        f"{name} · frozen 2024 replay",
        view["evaluation_id"],
        f"{REGIONS[region]} · origin {issue} · saved out-of-sample predictions · target year 2024",
    )
    if not view["complete_grid"]:
        st.warning(
            "Partial boundary curve: only targets present in the frozen 2024 evaluation are shown."
        )
    points = pd.DataFrame(view["rows"])
    points["evaluation_id"] = view["evaluation_id"]
    points["model_role"] = "chosen"
    if compare:
        reference = api(
            "GET", "/evidence/final/curve", params={"origin_ts_utc": issue, "role": "reference"}
        )
        other = pd.DataFrame(reference["rows"])
        keys = ["region_code", "origin_ts_utc", "target_ts_utc", "horizon_hours"]
        points = points.merge(
            other[keys + ["prediction_mw"]].rename(columns={"prediction_mw": "reference_mw"}),
            on=keys,
            how="outer",
            validate="one_to_one",
        )
        if points.loc[points.eligible.eq(True), "reference_mw"].isna().any():
            st.warning(
                "The reference has missing eligible predictions; comparison coverage is incomplete."
            )
    curve_view(api, points, region, horizon, zone, "final", historical=True)
    st.caption(
        "This view reads stored predictions. It does not run the 2026 model on past "
        "dates. Revised historical actuals do not reconstruct historical retrieval vintages."
    )
    with st.expander("Evaluation provenance"):
        st.json({k: v for k, v in view.items() if k != "rows"})


def performance(api):
    mode = st.radio(
        "Evidence period",
        ["Final evaluation 2024", "Development 2021–2023", "Live performance"],
        horizontal=True,
    )
    if mode == "Development 2021–2023":
        st.info(
            "Development evidence explains model selection; it is separate from final "
            "and live accuracy."
        )
        st.caption(
            "Selection favored the simpler candidate within 0.01 percentage points "
            "of primary WAPE. "
            "Trial 36 was selected; trial 39 had slightly lower development error."
        )
        render_release_research(api, stage="Development 2021–2023")
        return
    if mode == "Live performance":
        if not api("GET", "/capabilities")["live_storage"]:
            st.info("No live storage is available yet.")
            return
        now = pd.Timestamp.now(tz="UTC")
        days = st.slider("Recent origin window · days", 1, 31, 7)
        vintage = st.selectbox("Scoring vintage", ["latest", "first"])
        result = api(
            "GET",
            "/live/performance",
            params={
                "start": (now.floor("h") - pd.Timedelta(days=days)).isoformat(),
                "end": now.floor("h").isoformat(),
                "vintage": vintage,
            },
        )
        context(
            "Prospective live performance",
            ", ".join(result["release_ids"]) or "No issued release",
            f"Origins {result['origin_start']} to {result['origin_end']} · {vintage} "
            f"actuals · refreshed {result['checked_at']}",
        )
        st.caption(
            "This period may include several listed releases. Forecast instances are "
            "not unique consumed electricity."
        )
        metrics_cards(result["point"], result["mean_regional_wape_percent"])
        st.write(
            f"Mature targets: {result['mature_instances']:,} · Scored targets: "
            f"{result['scored_instances']:,}"
        )
        st.caption(
            "Scheduled-job availability, including absent forecasts, is shown in "
            "System health. The score above is conditional on saved forecasts and "
            "available actuals."
        )
        if result["interval"]:
            st.write(
                "Nominal 90% interval coverage: "
                + fmt(
                    result["interval"]["coverage"] * 100
                    if result["interval"]["coverage"] is not None
                    else None,
                    "%",
                )
            )
            st.write(
                "Mean interval width: "
                + fmt(result["interval"]["mean_width_mw"], " MW")
                + " · Interval score: "
                + fmt(result["interval"]["interval_score_mw"], " MW")
            )
        if result["breakdowns"]:
            dimension = st.selectbox("Live breakdown", list(result["breakdowns"]))
            st.dataframe(
                pd.DataFrame(result["breakdowns"][dimension]), hide_index=True, width="stretch"
            )
        return
    if not api("GET", "/capabilities")["final_evidence"]:
        st.info("Final evidence is unavailable.")
        return
    catalog = api("GET", "/evidence/final/catalog")
    decision = catalog["decision"]
    context(
        "Final evaluation · 2024",
        catalog["evaluation_id"],
        "Frozen pre-2024 models · 12 regions equally weighted · all 24 horizons",
    )
    dimension = st.selectbox(
        "Error breakdown", ["horizon_hours", "region_code", "season", "week", "year"]
    )
    chosen = api(
        "GET", "/evidence/final/diagnostics", params={"role": "chosen", "dimension": dimension}
    )
    summary = chosen["summary"] or {}
    metrics_cards(summary.get("aggregate"), decision["primary_wape_percent"])
    st.caption(
        f"Regional Ridge reference: {decision['reference_wape_percent']:.4f}% mean "
        f"regional WAPE. Aggregate demand-weighted WAPE: "
        f"{fmt(summary.get('aggregate', {}).get('wape_percent'), '%')}."
    )
    compare = api(
        "GET", "/evidence/final/diagnostics", params={"role": "reference", "dimension": dimension}
    )
    chart = pd.concat(
        [
            pd.DataFrame(chosen["rows"]).assign(model="LightGBM"),
            pd.DataFrame(compare["rows"]).assign(model="Regional Ridge"),
        ],
        ignore_index=True,
    )
    if len(chart):
        st.plotly_chart(
            px.bar(
                chart,
                x=dimension,
                y="wape_percent",
                color="model",
                barmode="group",
                title="Matched final evaluation · WAPE %",
            ),
            width="stretch",
        )
        st.dataframe(chart, hide_index=True, width="stretch")
    intervals = summary.get("intervals", {})
    st.write(
        "Nominal 90% interval coverage: "
        + fmt(intervals.get("coverage", 0) * 100, "%")
        + " · Mean width: "
        + fmt(intervals.get("mean_width_mw"), " MW")
        + " · Interval score: "
        + fmt(intervals.get("interval_score_mw"), " MW")
    )
    st.write(
        "Complete-curve peak magnitude MAE: "
        + fmt(summary.get("peak_magnitude_mae_mw"), " MW")
        + " · Peak time MAE: "
        + fmt(summary.get("peak_time_mae_hours"), " hours")
    )
    st.dataframe(
        pd.DataFrame(
            [{"Gate": k.replace("_", " "), "Passed": v} for k, v in decision["gates"].items()]
        ),
        hide_index=True,
        width="stretch",
    )
    ci = decision["paired_95_ci"]
    st.caption(
        f"Paired seven-day block bootstrap: 95% interval [{ci['lower_pp']:.3f}, "
        f"{ci['upper_pp']:.3f}] percentage points, candidate minus Ridge. Negative "
        f"favors LightGBM."
    )
    st.write(
        "The definitive-only check excludes 24 consolidated half-hours (12 regional "
        "hourly targets) from the same saved predictions. It is a sensitivity check, "
        "not a second selection opportunity."
    )
    with st.expander("Residual and interval diagnostics"):
        kind = st.selectbox(
            "Diagnostic",
            [
                "residual_quantiles",
                "residual_autocorrelation",
                "intervals_by_region_code",
                "intervals_by_horizon_hours",
            ],
        )
        diagnostic = pd.DataFrame(
            api("GET", "/evidence/final/distribution", params={"kind": kind, "role": "chosen"})[
                "rows"
            ]
        )
        if len(diagnostic):
            st.dataframe(diagnostic, hide_index=True, width="stretch")
            if "coverage" in diagnostic:
                axis = "region_code" if "region_code" in diagnostic else "horizon_hours"
                figure = px.bar(
                    diagnostic, x=axis, y="coverage", title="Nominal 90% interval coverage"
                )
                figure.add_hline(y=0.9, line_dash="dash")
                st.plotly_chart(figure, width="stretch")
        else:
            st.info("This diagnostic is unavailable.")
    with st.expander("Full decision, interval and sensitivity evidence"):
        st.json(decision)
    st.caption(
        "Nominal interval coverage is not a distribution-free guarantee for dependent "
        "time series. Live reliability is assessed separately."
    )


def system_health(api):
    caps = api("GET", "/capabilities")
    st.subheader("System health")
    st.caption(
        "Interface readiness, model availability, worker scheduling and data "
        "freshness are separate checks."
    )
    st.dataframe(
        pd.DataFrame(
            [{"Capability": k, "Available": v} for k, v in caps.items() if isinstance(v, bool)]
        ),
        hide_index=True,
        width="stretch",
    )
    if not caps["live_storage"]:
        st.warning("Live database unavailable. Check the runtime location and worker startup.")
        return
    health = api("GET", "/live/health")
    if health["worker_alive"]:
        st.success("Worker heartbeat is current")
    else:
        st.error(
            "Worker heartbeat is stale or absent. Check the worker process; do not "
            "assume forecasts are being issued."
        )
    st.caption(f"Checked {health['checked_at']} · Worker heartbeat {health['worker_heartbeat']}")
    audit = health["seven_day_evidence"]["prospective_audit"]
    cards = st.columns(3)
    cards[0].metric("Saved regional forecasts", health["saved_forecasts"])
    cards[1].metric("Elapsed pilot days", fmt(health["seven_day_evidence"]["elapsed_days"]))
    availability = audit.get("availability_due_so_far")
    cards[2].metric(
        "Successful scheduled jobs",
        fmt(availability * 100 if availability is not None else None, "%"),
    )
    st.write(
        f"Accounted jobs: {audit.get('accounted_jobs', 0)} / "
        f"{audit.get('jobs_due_so_far', 0)} due · Unaccounted: "
        f"{audit.get('unaccounted_jobs', 0)} · Full window: 2,016 jobs"
    )
    st.caption(
        "Elapsed time is not successful availability. Seven days describes pipeline "
        "behavior, not seasonal forecast reliability."
    )
    st.subheader("Demand freshness")
    st.dataframe(pd.DataFrame(health["freshness"]), hide_index=True, width="stretch")
    st.subheader("Recent attempts and recovery")
    from powercast.v2.status_view import source_attempt_summary

    failures = source_attempt_summary(health["recent_jobs"])
    if failures:
        st.dataframe(pd.DataFrame(failures), hide_index=True, width="stretch")
        st.caption(
            "Recovery is shown only when a later successful attempt is explicitly logged. "
            "An absent recovery record is not proof that a source is still failing."
        )
    jobs = pd.DataFrame(health["recent_jobs"])
    if len(jobs):
        st.dataframe(jobs, hide_index=True, width="stretch")
    st.caption(
        "A historical failure remains in the attempt log after recovery. Demand "
        "fetch, consolidated-revision refresh and optional weather are separate jobs. "
        "Inspect timestamps and later successful attempts."
    )
    with st.expander("Technical pilot evidence"):
        st.json(audit)
    if st.button("Refresh system health"):
        st.rerun()
