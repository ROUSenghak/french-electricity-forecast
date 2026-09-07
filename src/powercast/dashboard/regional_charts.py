"""Linked benchmark charts. Geometry is projected locally; no map tiles are fetched."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from powercast.dashboard.charts import ACTUAL, FORECAST, style
from powercast.serving.experiment_data import MODELS, REGIONS

MISSING = "#DFE5EA"
DEMAND_SCALE = [[0, "#E3F3F2"], [0.5, "#57A9B0"], [1, "#075265"]]
ERROR_SCALE = [[0, "#2166AC"], [0.5, "#F5F5F2"], [1, "#B35806"]]
MODEL_COLORS = {
    "regional_ridge_calendar_load": FORECAST,
    "ridge_calendar_load": "#8A559F",
    "ridge_calendar_load_weather": "#4C7B3F",
    "weekly_naive": "#9E6B2E",
    "arima_210": "#C05D79",
    "sarima_100_100_24": "#5361B7",
}
SHORT_MODELS = {
    "regional_ridge_calendar_load": "Regional Ridge",
    "ridge_calendar_load": "Pooled Ridge",
    "ridge_calendar_load_weather": "Ridge + lagged weather",
    "weekly_naive": "Weekly naïve",
    "arima_210": "ARIMA",
    "sarima_100_100_24": "SARIMA",
}


def metric_values(frame, model, metric):
    if metric == "Observed demand":
        return frame.target_load_mw
    if metric == "Forecast error":
        return frame[model] - frame.target_load_mw
    return frame[model]


def color_limits(frame, model, metric):
    values = metric_values(frame, model, metric).dropna()
    limit = max(float(values.abs().max()), 1.0) if len(values) else 1.0
    if metric == "Forecast error":
        return -limit, limit
    return (min(0.0, float(values.min())) if len(values) else 0.0), limit


def region_map(frame, geography, model, horizon, region, metric):
    low, high = color_limits(frame, model, metric)
    colors = ERROR_SCALE if metric == "Forecast error" else DEMAND_SCALE
    hour = frame.loc[frame.horizon_hours.eq(horizon)].set_index("region_code")
    values = metric_values(hour, model, metric)
    figure = go.Figure()
    for area in geography["regions"]:
        code = area["code"]
        value = values.get(code, np.nan)
        color = (
            MISSING
            if pd.isna(value)
            else sample_colorscale(colors, [min(1, max(0, (value - low) / (high - low)))])[0]
        )
        x, y = [], []
        for polygon in area["polygons"]:
            x.extend([p[0] for p in polygon] + [None])
            y.extend([p[1] for p in polygon] + [None])
        figure.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="lines",
                fill="toself",
                fillcolor=color,
                line=dict(
                    color=ACTUAL if code == region else "#FFFFFF",
                    width=2.5 if code == region else 0.8,
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    areas = [a for a in geography["regions"] if a["code"] in REGIONS]
    figure.add_trace(
        go.Scatter(
            x=[a["center"][0] for a in areas],
            y=[a["center"][1] for a in areas],
            mode="markers+text",
            text=[a["code"] for a in areas],
            textfont=dict(color=ACTUAL, size=10),
            marker=dict(size=24, color="white", line=dict(color=ACTUAL, width=1)),
            selected=dict(marker=dict(opacity=1)),
            unselected=dict(marker=dict(opacity=1)),
            customdata=[
                [
                    a["code"],
                    a["name"],
                    "Unavailable"
                    if pd.isna(values.get(a["code"]))
                    else f"{values[a['code']]:,.1f} MW",
                ]
                for a in areas
            ],
            hovertemplate="%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
            showlegend=False,
        )
    )
    # An invisible pair carries an honest, fixed scale without colouring the selection markers.
    figure.add_trace(
        go.Scatter(
            x=[None, None],
            y=[None, None],
            mode="markers",
            hoverinfo="skip",
            showlegend=False,
            marker=dict(
                color=[low, high],
                cmin=low,
                cmax=high,
                colorscale=colors,
                showscale=bool(metric_values(frame, model, metric).notna().any()),
                colorbar=dict(title="MW", thickness=10, len=0.7),
            ),
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=415,
        margin=dict(l=0, r=5, t=5, b=5),
        clickmode="event+select",
        hovermode="closest",
        dragmode=False,
        xaxis=dict(visible=False, fixedrange=True, range=[80, 1280]),
        yaxis=dict(
            visible=False, fixedrange=True, scaleanchor="x", scaleratio=1, range=[6020, 7150]
        ),
        plot_bgcolor="white",
    )
    return figure


def regional_series(frame, region, model, horizon, comparisons):
    rows = frame.loc[frame.region_code.eq(region)].sort_values("horizon_hours")
    figure = go.Figure()
    for key, name, color, dash in [
        ("target_load_mw", "Observed", ACTUAL, "solid"),
        *[
            (m, SHORT_MODELS[m], MODEL_COLORS[m], "dash" if m == model else "dot")
            for m in dict.fromkeys([model, *comparisons])
        ],
    ]:
        figure.add_trace(
            go.Scatter(
                x=rows.target_ts_utc,
                y=rows[key],
                mode="lines",
                name=name,
                line=dict(
                    color=color, width=3 if key in (model, "target_load_mw") else 1.7, dash=dash
                ),
                connectgaps=False,
                hovertemplate="%{y:,.1f} MW<extra>%{fullData.name}</extra>",
            )
        )
    target = rows.loc[rows.horizon_hours.eq(horizon), "target_ts_utc"].iloc[0]
    figure.add_shape(
        type="line",
        x0=target,
        x1=target,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#8795A6", dash="dot"),
    )
    figure.update_xaxes(title="Target hour (UTC)", tickformat="%d %b<br>%H:%M")
    style(figure, "Mean hourly demand (MW)", height=415)
    figure.update_layout(legend=dict(font=dict(size=11), y=1.18), margin=dict(t=55))
    return figure


def error_heatmap(frame, model, region, horizon):
    rows = frame.assign(error=frame[model] - frame.target_load_mw)
    grid = rows.pivot(index="region_code", columns="horizon_hours", values="error").reindex(
        index=list(REGIONS), columns=range(1, 25)
    )
    low, high = color_limits(frame, model, "Forecast error")
    figure = go.Figure(
        go.Heatmap(
            x=list(grid.columns),
            y=list(REGIONS),
            z=grid.to_numpy(),
            zmin=low,
            zmax=high,
            colorscale=ERROR_SCALE,
            xgap=2,
            ygap=2,
            hoverongaps=False,
            hoverinfo="skip",
            showscale=bool(np.isfinite(grid.to_numpy()).any()),
            colorbar=dict(title="Error (MW)", thickness=10),
        )
    )
    # Heatmap cells do not emit Plotly selection events. Overlay selectable points.
    custom = [
        [
            code,
            h,
            REGIONS[code],
            "Unavailable" if pd.isna(grid.loc[code, h]) else f"{grid.loc[code, h]:+,.1f} MW",
        ]
        for code in REGIONS
        for h in range(1, 25)
    ]
    figure.add_trace(
        go.Scatter(
            x=[r[1] for r in custom],
            y=[r[0] for r in custom],
            mode="markers",
            # Keep hit markers narrower than mobile cells so adjacent hours cannot overlap.
            marker=dict(size=4, color="rgba(0,0,0,0)"),
            customdata=custom,
            selected=dict(marker=dict(opacity=1)),
            unselected=dict(marker=dict(opacity=1)),
            hovertemplate=(
                "%{customdata[2]} · +%{customdata[1]}h<br>%{customdata[3]}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[horizon],
            y=[region],
            mode="markers",
            marker=dict(size=14, symbol="square-open", color=ACTUAL, line=dict(width=2)),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=440,
        margin=dict(l=0, r=10, t=15, b=40),
        clickmode="event+select",
        hovermode="closest",
        dragmode=False,
        plot_bgcolor=MISSING,
        xaxis=dict(
            title="Forecast horizon (elapsed hours)",
            dtick=2,
            range=[0.5, 24.5],
            fixedrange=True,
            showgrid=False,
        ),
        yaxis=dict(
            range=[len(REGIONS) - 0.5, -0.5],
            type="category",
            categoryorder="array",
            categoryarray=list(REGIONS),
            tickmode="array",
            tickvals=list(REGIONS),
            ticktext=list(REGIONS),
            title="Region code",
            fixedrange=True,
            showgrid=False,
            tickfont=dict(size=11),
        ),
    )
    return figure


def comparison_scores(frame, region):
    rows = frame.loc[frame.region_code.eq(region) & frame.common_eligible]
    result = []
    for model, label in MODELS.items():
        error = rows[model] - rows.target_load_mw
        total = rows.target_load_mw.abs().sum()
        result.append(
            {
                "Model": label,
                "Matched hours": len(rows),
                "MAE (MW)": error.abs().mean(),
                "RMSE (MW)": np.sqrt((error**2).mean()),
                "WAPE (%)": error.abs().sum() / total * 100 if total else np.nan,
                "Bias (MW)": error.mean(),
            }
        )
    return pd.DataFrame(result).sort_values("MAE (MW)")
