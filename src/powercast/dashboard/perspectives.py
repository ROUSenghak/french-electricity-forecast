"""Optional 3D and radar views of one issued forecast cohort, without refitting models."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from powercast.dashboard.charts import ACTUAL, FORECAST
from powercast.dashboard.regional_charts import MODEL_COLORS
from powercast.serving.experiment_data import MODELS, REGIONS

COLORS = [FORECAST, "#9E6B2E", "#8A559F"]
DASHES = ["solid", "dash", "dot"]
LABEL_COLORS = {MODELS[key]: color for key, color in MODEL_COLORS.items()}


def forecast_grid(frame):
    """Restore absent hours as gaps and reject accidental pooling of issue times."""
    rows = frame.copy()
    if "origin_ts_utc" in rows and pd.to_datetime(rows.origin_ts_utc, utc=True).nunique() != 1:
        raise ValueError("Perspectives require exactly one forecast origin")
    rows["region_code"] = rows.region_code.astype(str).str.zfill(2)
    if not rows.region_code.isin(REGIONS).all() or not rows.horizon_hours.isin(range(1, 25)).all():
        raise ValueError("Unsupported region or horizon")
    if rows.duplicated(["region_code", "horizon_hours"]).any():
        raise ValueError("Duplicate region/horizon forecasts")
    rows["_record_present"] = True
    grid = pd.MultiIndex.from_product(
        [list(REGIONS), range(1, 25)], names=["region_code", "horizon_hours"]
    )
    return rows.set_index(["region_code", "horizon_hours"]).reindex(grid).reset_index()


def forecast_3d(frame, prediction, selected_region, *, observations=True):
    rows = forecast_grid(frame)
    figure = go.Figure()
    series = [(prediction, "Forecast", FORECAST, "solid")]
    if observations and "target_load_mw" in rows:
        series.append(("target_load_mw", "Observed", ACTUAL, "dash"))
    for column, label, color, dash in series:
        legend_shown = False
        for position, (code, name) in enumerate(REGIONS.items()):
            part = rows.loc[rows.region_code.eq(code)]
            values = pd.to_numeric(part[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if not values.notna().any():
                continue
            figure.add_trace(
                go.Scatter3d(
                    x=part.horizon_hours.tolist(),
                    y=[position] * 24,
                    z=values.tolist(),
                    mode="lines+markers",
                    name=label,
                    legendgroup=label,
                    showlegend=not legend_shown,
                    line=dict(color=color, dash=dash, width=6 if code == selected_region else 2),
                    marker=dict(size=3 if code == selected_region else 1.5, color=color),
                    opacity=1 if code == selected_region else 0.4,
                    connectgaps=False,
                    customdata=[[name, code]] * 24,
                    hovertemplate=(
                        "%{customdata[0]} (%{customdata[1]}) · +%{x}h"
                        "<br>%{z:,.1f} MW<extra>%{fullData.name}</extra>"
                    ),
                )
            )
            legend_shown = True
    figure.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=15, r=15, t=30, b=20),
        font=dict(color=ACTUAL, size=12),
        legend=dict(orientation="h", y=1.05),
        uirevision="forecast-perspective",
        scene=dict(
            xaxis=dict(title="Horizon · hours", range=[1, 24], tickvals=[1, 6, 12, 18, 24]),
            yaxis=dict(
                title="Region code",
                tickvals=list(range(0, len(REGIONS), 2)),
                ticktext=list(REGIONS)[::2],
            ),
            zaxis=dict(title="Demand · MW", rangemode="tozero"),
            camera=dict(eye=dict(x=2.2, y=-2.5, z=1.6)),
        ),
    )
    return figure


def regional_error_profile(frame, models, eligibility):
    rows = forecast_grid(frame)
    result = []
    for code, name in REGIONS.items():
        part = rows.loc[rows.region_code.eq(code)]
        actual = pd.to_numeric(part.target_load_mw, errors="coerce")
        eligible = part[eligibility].eq(True) & np.isfinite(actual)
        inputs = part.get("input_eligible", part[eligibility]).eq(True)
        denominator = actual.loc[eligible].abs().sum()
        for model, label in models.items():
            prediction = pd.to_numeric(part[model], errors="coerce")
            complete = (
                part._record_present.eq(True).all()
                and eligible.any()
                and np.isfinite(prediction.loc[eligible]).all()
            )
            wape = (
                100 * (prediction.loc[eligible] - actual.loc[eligible]).abs().sum() / denominator
                if complete and denominator > 0
                else np.nan
            )
            result.append(
                {
                    "Model": label,
                    "Region code": code,
                    "Region": name,
                    "WAPE (%)": wape,
                    "Eligible hours": int(eligible.sum()),
                    "Expected hours": 24,
                    "Available records": int(part._record_present.eq(True).sum()),
                    "Forecast coverage (%)": 100 * np.isfinite(prediction.loc[inputs]).mean()
                    if inputs.any()
                    else np.nan,
                }
            )
    return pd.DataFrame(result)


def error_radar(scores):
    figure = go.Figure()
    values = pd.to_numeric(scores["WAPE (%)"], errors="coerce")
    finite = values[np.isfinite(values)]
    limit = max(1.0, float(finite.max()) * 1.1) if len(finite) else 1.0
    for index, (model, group) in enumerate(scores.groupby("Model", sort=False)):
        group = group.set_index("Region code").reindex(REGIONS)
        codes = [*REGIONS, next(iter(REGIONS))]
        radial = [*group["WAPE (%)"].tolist(), group["WAPE (%)"].iloc[0]]
        figure.add_trace(
            go.Scatterpolar(
                r=radial,
                theta=codes,
                name=model,
                mode="lines+markers",
                fill="none",
                connectgaps=False,
                line=dict(
                    color=LABEL_COLORS.get(model, COLORS[index % 3]),
                    dash=DASHES[index % 3],
                    width=2,
                ),
                customdata=[[REGIONS[c]] for c in codes],
                hovertemplate="%{customdata[0]}<br>WAPE %{r:.2f}%<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=480,
        margin=dict(l=35, r=35, t=55, b=65),
        font=dict(color=ACTUAL, size=12),
        legend=dict(orientation="h", y=-0.15, x=0),
        polar=dict(
            radialaxis=dict(range=[0, limit], ticksuffix="%", angle=90),
            angularaxis=dict(categoryorder="array", categoryarray=list(REGIONS)),
        ),
    )
    return figure


def render_3d(frame, prediction, region, *, key, scope, observations=True):
    if st.checkbox("Show 3D forecast profiles", key=f"{key}_3d"):
        st.markdown("**3D · forecast profiles across regions**")
        st.caption(scope)
        st.plotly_chart(
            forecast_3d(frame, prediction, region, observations=observations),
            width="stretch",
            key=f"{key}_3d_chart",
            config={"displayModeBar": False},
        )
        st.caption(
            f"Drag to rotate; pinch or scroll to zoom. {REGIONS[region]} is highlighted. "
            "Region codes are separate categories, not geographic distance. Gaps remain missing. "
            "Use the 2D curve above for precise values and uncertainty bands."
        )


def render_radar(frame, models, eligibility, *, key, scope):
    if st.checkbox("Show regional error radar", key=f"{key}_radar"):
        st.markdown("**Radar · which regions have larger relative errors?**")
        st.caption(scope)
        if len(models) > 1:
            chosen = st.multiselect(
                "Radar models (up to three)",
                list(models),
                default=list(models)[:2],
                format_func=models.get,
                max_selections=3,
                key=f"{key}_radar_models",
            )
            if not chosen:
                st.info("Select a model to display its regional errors.")
                return
            models = {name: models[name] for name in chosen}
        scores = regional_error_profile(frame, models, eligibility)
        if scores["WAPE (%)"].notna().any():
            st.plotly_chart(error_radar(scores), width="stretch", key=f"{key}_radar_chart")
        else:
            st.info("No regional WAPE is available for this forecast window.")
        st.caption(
            "Each spoke is one region; every spoke uses WAPE (%), with zero at the centre. "
            "Smaller values mean less error. Missing scores are gaps, not zero. "
            "Polygon area is not an overall score, and this single origin cannot select a model."
        )
        st.dataframe(scores, hide_index=True, width="stretch")
