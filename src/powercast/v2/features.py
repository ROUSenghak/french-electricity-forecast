"""The same two-hour information set for development, evaluation and live inference."""

import numpy as np
import pandas as pd

from powercast.features.regional import CALENDAR_FEATURES, LOAD_FEATURES

FEATURES = ["region_code", *CALENDAR_FEATURES, *LOAD_FEATURES]
NUMERIC = FEATURES[1:]


def validate_hourly(frame):
    if frame.empty or frame.duplicated(["region_code", "target_ts_utc"]).any():
        raise ValueError("Empty hourly data or duplicate region/time keys")
    if str(frame.target_ts_utc.dtype) != "datetime64[ns, UTC]":
        raise ValueError("Hourly timestamps must be UTC nanoseconds")
    for _, rows in frame.groupby("region_code", sort=False):
        times = pd.DatetimeIndex(rows.target_ts_utc)
        if not times.equals(pd.date_range(times.min(), times.max(), freq="h")):
            raise ValueError("Preserve a complete ordered hourly grid, including missing values")


def build_features(hourly, horizon):
    if horizon not in range(1, 25):
        raise ValueError("Horizon must be 1..24")
    validate_hourly(hourly)
    frame = hourly[["region_code", "target_ts_utc", "target_load_mw", *CALENDAR_FEATURES]].copy()
    frame["origin_ts_utc"] = frame.target_ts_utc - pd.to_timedelta(horizon, unit="h")
    frame["horizon_hours"] = horizon
    frame["year"] = frame.target_ts_utc.dt.year
    grouped = hourly.groupby("region_code", sort=False).target_load_mw
    frame["load_latest_available_mw"] = grouped.shift(horizon + 2)
    frame["load_origin_lag_24h_mw"] = grouped.shift(horizon + 24)
    frame["load_origin_lag_168h_mw"] = grouped.shift(horizon + 168)
    frame["load_target_lag_168h_mw"] = grouped.shift(168)
    for window in (24, 168):
        rolled = grouped.transform(lambda x, size=window: x.rolling(size, min_periods=size).mean())
        frame[f"load_roll_{window}h_mean_mw"] = rolled.groupby(hourly.region_code).shift(
            horizon + 2
        )
    frame["load_change_latest_vs_24h_mw"] = (
        frame.load_latest_available_mw - frame.load_origin_lag_24h_mw
    )
    frame["input_eligible"] = np.isfinite(frame[NUMERIC].to_numpy(dtype=float)).all(axis=1)
    frame["eligible"] = frame.input_eligible & np.isfinite(frame.target_load_mw)
    return frame


def origin_features(hourly, origin, regions):
    """Discard unavailable labels before feature construction, including calendar-only targets."""
    from powercast.v2.protocol import origin as parse_origin

    origin = parse_origin(origin)
    start, end = origin - pd.Timedelta(hours=169), origin + pd.Timedelta(hours=24)
    frame = (
        hourly.loc[hourly.region_code.isin(regions) & hourly.target_ts_utc.between(start, end)]
        .copy()
        .sort_values(["region_code", "target_ts_utc"])
        .reset_index(drop=True)
    )
    expected = pd.MultiIndex.from_product(
        [sorted(regions), pd.date_range(start, end, freq="h")],
        names=["region_code", "target_ts_utc"],
    )
    if not frame.set_index(["region_code", "target_ts_utc"]).index.equals(expected):
        raise ValueError("Incomplete regional context from o-169h to o+24h")
    frame.loc[frame.target_ts_utc.gt(origin - pd.Timedelta(hours=2)), "target_load_mw"] = np.nan
    result = pd.concat(
        [build_features(frame, h).loc[lambda f: f.origin_ts_utc.eq(origin)] for h in range(1, 25)],
        ignore_index=True,
    )
    return result.sort_values(["region_code", "horizon_hours"]).reset_index(drop=True)
