"""France overview: one map of the 12 regions for a single forecast issue time.

Boundaries are IGN ADMIN EXPRESS regions, projected to Lambert-93 and simplified at 500 m
(``assets/france_regions.json``, built with ``serving.experiment_data.prepare_map``). The map
is drawn locally with Plotly polygons: no map tiles, tokens or downloads at run time.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from powercast.serving.experiment_data import REGIONS

ASSET = Path(__file__).with_name("assets") / "france_regions.json"
INK = "#23364D"
NO_DATA = "#DFE5EA"
CHANGE = "Change vs same hour last week"
DEMAND = "Forecast demand"
# Diverging blue (lower) to red (higher) around a grey "no change"; sequential blue for MW.
CHANGE_SCALE = [
    [0, "#2370cd"],
    [0.25, "#84b9f3"],
    [0.5, "#efefef"],
    [0.75, "#f09a9a"],
    [1, "#d63c3d"],
]
DEMAND_SCALE = [[0, "#cce3fd"], [0.5, "#519ced"], [1, "#0f4a96"]]
# The colour scale spans at least ±5 %, so an ordinary day does not look dramatic.
MIN_CHANGE_LIMIT = 5.0
WEEK = pd.Timedelta(days=7)
COLUMNS = ["region_code", "target_ts_utc", "horizon_hours", "prediction_mw", "lower_mw", "upper_mw"]


@cache
def geography():
    return json.loads(ASSET.read_text(encoding="utf-8"))


def overview(rows, runs):
    """One row per region and forecast hour, with the actual demand one week earlier.

    Last week's demand comes from the history saved with each forecast: the 168 hours ending
    two hours before issue, which covers the same hour last week for all 24 forecast hours.
    A gap in that history leaves the change unknown (grey), never zero.
    """
    frame = rows.reindex(columns=COLUMNS).copy()
    frame["target_ts_utc"] = pd.to_datetime(frame.target_ts_utc, utc=True)
    past = [
        pd.DataFrame(run["history"], columns=["target_ts_utc", "target_load_mw"]).assign(
            region_code=run["region_code"]
        )
        for run in runs
        if run["history"]
    ]
    past = (
        pd.concat(past, ignore_index=True)
        if past
        else pd.DataFrame(columns=["target_ts_utc", "target_load_mw", "region_code"])
    )
    past["target_ts_utc"] = pd.to_datetime(past.target_ts_utc, utc=True) + WEEK
    past = past.rename(columns={"target_load_mw": "last_week_mw"}).drop_duplicates(
        ["region_code", "target_ts_utc"], keep="last"
    )
    frame = frame.merge(past, on=["region_code", "target_ts_utc"], how="left")
    for column in ["prediction_mw", "lower_mw", "upper_mw", "last_week_mw"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["horizon_hours"] = frame.horizon_hours.astype(int)
    base = frame.last_week_mw.where(frame.last_week_mw > 0)
    frame["change_pct"] = 100 * (frame.prediction_mw / base - 1)
    return frame.sort_values(["horizon_hours", "region_code"]).reset_index(drop=True)


def values(frame, metric):
    return frame.change_pct if metric == CHANGE else frame.prediction_mw


def limits(frame, metric):
    """Colour limits over all 24 hours, so moving the hour never recolours an equal value."""
    data = values(frame, metric).dropna()
    if metric == CHANGE:
        bound = max(MIN_CHANGE_LIMIT, float(data.abs().max()) if len(data) else 0.0)
        return -bound, bound
    if not len(data):
        return 0.0, 1.0
    low, high = float(data.min()), float(data.max())
    return (low, high) if high > low else (low - 1, high + 1)


def label(value, metric):
    if pd.isna(value):
        return "—"
    return f"{value:+.1f} %" if metric == CHANGE else f"{value / 1000:.1f} GW"


def mw(value):
    return "—" if pd.isna(value) else f"{value:,.0f} MW"


def france_map(frame, horizon, region, metric):
    low, high = limits(frame, metric)
    scale = CHANGE_SCALE if metric == CHANGE else DEMAND_SCALE
    hour = frame.loc[frame.horizon_hours.eq(horizon)].set_index("region_code")
    shown = values(hour, metric)
    figure = go.Figure()
    for area in geography()["regions"]:
        code = area["code"]
        value = shown.get(code, np.nan)
        color = (
            NO_DATA
            if pd.isna(value)
            else sample_colorscale(scale, [min(1.0, max(0.0, (value - low) / (high - low)))])[0]
        )
        x, y = [], []
        for polygon in area["polygons"]:
            x.extend([p[0] for p in polygon] + [None])
            y.extend([p[1] for p in polygon] + [None])
        figure.add_scatter(
            x=x,
            y=y,
            mode="lines",
            fill="toself",
            fillcolor=color,
            line=dict(color=INK if code == region else "#FFFFFF", width=3 if code == region else 1),
            hoverinfo="skip",
            showlegend=False,
        )
    # Centre markers carry the labels, the hover and the click that selects a region.
    areas = [a for a in geography()["regions"] if a["code"] in REGIONS]
    details = []
    for area in areas:
        code = area["code"]
        row = hour.loc[code] if code in hour.index else None
        if row is None:
            details.append([code, REGIONS[code], "No forecast issued at this time", "", "", ""])
            continue
        has_range = pd.notna(row.lower_mw) and pd.notna(row.upper_mw)
        details.append(
            [
                code,
                REGIONS[code],
                f"Forecast: {mw(row.prediction_mw)}",
                f"<br>90 % range: {row.lower_mw:,.0f} – {row.upper_mw:,.0f} MW"
                if has_range
                else "",
                f"<br>Same hour last week: {mw(row.last_week_mw)}",
                f"<br>Change: {label(row.change_pct, CHANGE)}",
            ]
        )
    figure.add_scatter(
        x=[a["center"][0] for a in areas],
        y=[a["center"][1] for a in areas],
        mode="markers+text",
        text=[label(shown.get(a["code"], np.nan), metric) for a in areas],
        textposition="top center",
        textfont=dict(color=INK, size=13, weight="bold", shadow="auto"),
        marker=dict(
            size=[16 if a["code"] == region else 11 for a in areas],
            color=[INK if a["code"] == region else "white" for a in areas],
            line=dict(color=INK, width=1.5),
        ),
        selected=dict(marker=dict(opacity=1)),
        unselected=dict(marker=dict(opacity=1)),
        customdata=details,
        hovertemplate=(
            "<b>%{customdata[1]}</b><br>%{customdata[2]}%{customdata[3]}%{customdata[4]}"
            "%{customdata[5]}<extra></extra>"
        ),
        showlegend=False,
    )
    corse = next(a for a in geography()["regions"] if a["code"] == "94")
    figure.add_scatter(
        x=[corse["center"][0]],
        y=[corse["center"][1]],
        mode="text",
        text=["no data"],
        textfont=dict(color="#6B7A8C", size=11),
        hovertemplate="<b>Corse</b><br>RTE publishes no regional data for Corse<extra></extra>",
        showlegend=False,
    )
    # An invisible pair draws a fixed colour bar without colouring the markers.
    figure.add_scatter(
        x=[None, None],
        y=[None, None],
        mode="markers",
        hoverinfo="skip",
        showlegend=False,
        marker=dict(
            color=[low, high],
            cmin=low,
            cmax=high,
            colorscale=scale,
            showscale=bool(values(frame, metric).notna().any()),
            colorbar=dict(
                title=dict(text="vs last week" if metric == CHANGE else "MW", side="top"),
                ticksuffix=" %" if metric == CHANGE else "",
                tickformat="+.0f" if metric == CHANGE else ",.0f",
                # Horizontal, in the empty Atlantic corner, so the map keeps the full width.
                orientation="h",
                x=0.01,
                xanchor="left",
                y=0.03,
                yanchor="bottom",
                thickness=10,
                len=0.3,
                outlinewidth=0,
            ),
        ),
    )
    figure.update_layout(
        template="plotly_white",
        height=600,
        margin=dict(l=0, r=0, t=0, b=0),
        clickmode="event+select",
        hovermode="closest",
        dragmode=False,
        font=dict(color=INK, size=13),
        xaxis=dict(visible=False, fixedrange=True, range=[80, 1280]),
        yaxis=dict(
            visible=False, fixedrange=True, scaleanchor="x", scaleratio=1, range=[6020, 7150]
        ),
        plot_bgcolor="white",
    )
    return figure


def clicked_region(selection):
    """The region code of a clicked map marker, or None (deselect, Corse, empty click)."""
    for point in (selection or {}).get("points", []):
        data = point.get("customdata")
        if isinstance(data, list) and data and data[0] in REGIONS:
            return data[0]
    return None


def ranking(frame, horizon, metric):
    """Table beside the map: all 12 regions at the selected hour, largest first."""
    hour = frame.loc[frame.horizon_hours.eq(horizon)].set_index("region_code")
    hour = hour.reindex(list(REGIONS))
    table = pd.DataFrame(
        {
            "Region": [REGIONS[c] for c in hour.index],
            "Forecast (MW)": hour.prediction_mw.round(0).to_numpy(),
            "vs last week (%)": hour.change_pct.round(1).to_numpy(),
        }
    )
    key = "vs last week (%)" if metric == CHANGE else "Forecast (MW)"
    return table.sort_values(key, ascending=False, na_position="last").reset_index(drop=True)
