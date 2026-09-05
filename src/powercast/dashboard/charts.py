"""Plotly charts for one saved forecast; never aggregate different forecast vintages."""

import pandas as pd
import plotly.graph_objects as go

ACTUAL = "#23364D"
FORECAST = "#167D9A"


def style(figure, y_title, height=390):
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=15, r=20, t=35, b=35),
        font=dict(family="sans-serif", size=13, color=ACTUAL),
        legend=dict(orientation="h", y=1.13, x=0),
        yaxis_title=y_title,
        hovermode="x unified",
    )
    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(gridcolor="#E7EDF2", zerolinecolor="#AAB7C4")
    return figure


def demand_chart(run, show_actuals=True):
    prediction, history = pd.DataFrame(run["predictions"]), pd.DataFrame(run["history"])
    figure = go.Figure()
    for frame, column, name, color, dash in [
        (history, "target_load_mw", "Observed history", ACTUAL, "solid"),
        (prediction, "prediction_mw", "Ridge forecast", FORECAST, "dash"),
    ]:
        figure.add_trace(
            go.Scatter(
                x=frame.target_ts_utc,
                y=frame[column],
                name=name,
                mode="lines",
                line=dict(color=color, width=2.5, dash=dash),
                connectgaps=False,
                hovertemplate="%{y:,.1f} MW<extra></extra>",
            )
        )
    if show_actuals:
        figure.add_trace(
            go.Scatter(
                x=prediction.target_ts_utc,
                y=prediction.target_load_mw,
                name="Actual after issuance",
                mode="lines",
                connectgaps=False,
                line=dict(color=ACTUAL, width=2.5),
                hovertemplate="%{y:,.1f} MW<extra></extra>",
            )
        )
    figure.add_shape(
        type="line",
        x0=run["origin_ts_utc"],
        x1=run["origin_ts_utc"],
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#8795A6", dash="dot"),
    )
    figure.add_annotation(
        x=run["origin_ts_utc"],
        y=1,
        yref="paper",
        text="Forecast origin",
        showarrow=False,
        xanchor="right",
        yanchor="bottom",
    )
    figure.update_xaxes(title="Hour (UTC)", tickformat="%d %b<br>%H:%M")
    return style(figure, "Mean hourly demand (MW)")


def error_chart(run):
    frame = pd.DataFrame(run["predictions"])
    figure = go.Figure(
        go.Bar(
            x=frame.horizon_hours,
            y=frame.error_mw,
            marker_color=FORECAST,
            hovertemplate="+%{x}h: %{y:+,.1f} MW<extra></extra>",
        )
    )
    figure.update_xaxes(title="Forecast horizon (elapsed hours)", dtick=2)
    figure.add_hline(y=0, line_color=ACTUAL, line_width=1)
    return style(figure, "Forecast − actual (MW)", height=260)
