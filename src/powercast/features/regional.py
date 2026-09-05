"""Origin-available regional features and Ridge pipelines from notebook 04."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from powercast.data.regional import DEVELOPMENT_END

CALENDAR_FEATURES = [
    "target_hour_sin",
    "target_hour_cos",
    "target_day_of_year_sin",
    "target_day_of_year_cos",
    "target_is_weekend",
    "target_is_public_holiday",
    "target_is_school_holiday",
    "target_is_dst",
]
LOAD_FEATURES = [
    "load_latest_available_mw",
    "load_origin_lag_24h_mw",
    "load_origin_lag_168h_mw",
    "load_target_lag_168h_mw",
    "load_roll_24h_mean_mw",
    "load_roll_168h_mean_mw",
    "load_change_latest_vs_24h_mw",
]
WEATHER_FEATURES = [
    "temperature_latest_available_c",
    "temperature_roll_24h_mean_c",
    "temperature_roll_24h_min_c",
    "temperature_roll_24h_max_c",
    "temperature_change_24h_c",
]
NO_WEATHER_FEATURES = ["region_code", *CALENDAR_FEATURES, *LOAD_FEATURES]
ALL_OPERATIONAL_FEATURES = [*NO_WEATHER_FEATURES, *WEATHER_FEATURES]


def build_horizon_frame(regional_model_frame, horizon_hours):
    horizon_hours = int(horizon_hours)
    frame = regional_model_frame[
        [
            "region_code",
            "region_name",
            "target_ts_utc",
            "target_local_hour",
            "target_year_utc",
            "target_load_mw",
            "annual_mean_population",
            *CALENDAR_FEATURES,
        ]
    ].copy()
    frame["origin_ts_utc"] = frame["target_ts_utc"] - pd.to_timedelta(horizon_hours, unit="h")
    frame["horizon_hours"] = horizon_hours

    grouped = regional_model_frame.groupby("region_code", sort=False)
    frame["load_latest_available_mw"] = grouped["target_load_mw"].shift(horizon_hours + 1)
    frame["load_origin_lag_24h_mw"] = grouped["target_load_mw"].shift(horizon_hours + 24)
    frame["load_origin_lag_168h_mw"] = grouped["target_load_mw"].shift(horizon_hours + 168)
    frame["load_target_lag_168h_mw"] = grouped["target_load_mw"].shift(168)
    frame["load_roll_24h_mean_mw"] = grouped["load_roll_24h_mean_at_t"].shift(horizon_hours + 1)
    frame["load_roll_168h_mean_mw"] = grouped["load_roll_168h_mean_at_t"].shift(horizon_hours + 1)
    frame["load_change_latest_vs_24h_mw"] = (
        frame["load_latest_available_mw"] - frame["load_origin_lag_24h_mw"]
    )

    frame["temperature_latest_available_c"] = grouped["temperature_c"].shift(horizon_hours + 48)
    frame["temperature_roll_24h_mean_c"] = grouped["temperature_roll_24h_mean_at_t"].shift(
        horizon_hours + 48
    )
    frame["temperature_roll_24h_min_c"] = grouped["temperature_roll_24h_min_at_t"].shift(
        horizon_hours + 48
    )
    frame["temperature_roll_24h_max_c"] = grouped["temperature_roll_24h_max_at_t"].shift(
        horizon_hours + 48
    )
    previous_temperature = grouped["temperature_c"].shift(horizon_hours + 72)
    frame["temperature_change_24h_c"] = (
        frame["temperature_latest_available_c"] - previous_temperature
    )

    latest_load_source = frame["target_ts_utc"] - pd.to_timedelta(horizon_hours + 1, unit="h")
    latest_weather_source = frame["target_ts_utc"] - pd.to_timedelta(horizon_hours + 48, unit="h")
    assert (latest_load_source + pd.to_timedelta(1, unit="h") <= frame["origin_ts_utc"]).all()
    assert (latest_weather_source + pd.to_timedelta(48, unit="h") <= frame["origin_ts_utc"]).all()
    assert frame["target_ts_utc"].max() < DEVELOPMENT_END
    return frame


def ridge_transformer(feature_names):
    numeric_features = [name for name in feature_names if name != "region_code"]
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            ("region", OneHotEncoder(handle_unknown="ignore"), ["region_code"]),
        ],
        sparse_threshold=1.0,
    )


def ridge_pipeline(feature_names, alpha):
    return Pipeline(
        [
            ("transform", ridge_transformer(feature_names)),
            ("ridge", Ridge(alpha=float(alpha), solver="lsqr", tol=1e-3)),
        ]
    )
