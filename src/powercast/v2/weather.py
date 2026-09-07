"""Separate matched-data lagged-weather ablation; never an automatic release candidate."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from powercast.data.manifest import write_json_atomic
from powercast.features.regional import WEATHER_FEATURES, ridge_pipeline
from powercast.v2.data import prepare_development
from powercast.v2.features import FEATURES, build_features
from powercast.v2.metrics import paired_bootstrap, primary_score
from powercast.v2.protocol import ROOT, stamp
from powercast.v2.study import ROW_COLUMNS, training_rows


def weather_features(hourly, horizon):
    frame = build_features(hourly, horizon)
    grouped = hourly.groupby("region_code", sort=False)
    frame["temperature_latest_available_c"] = grouped.temperature_c.shift(horizon + 48)
    for kind in ["mean", "min", "max"]:
        frame[f"temperature_roll_24h_{kind}_c"] = grouped[
            f"temperature_roll_24h_{kind}_at_t"
        ].shift(horizon + 48)
    frame["temperature_change_24h_c"] = (
        frame.temperature_latest_available_c - grouped.temperature_c.shift(horizon + 72)
    )
    frame["input_eligible"] &= np.isfinite(frame[WEATHER_FEATURES].to_numpy(float)).all(axis=1)
    frame["eligible"] = frame.input_eligible & frame.target_load_mw.notna()
    return frame


def matched_weather_study(output=ROOT):
    directory = output / "weather_challenger"
    directory.mkdir(exist_ok=True)
    if (directory / "comparison.json").exists():
        return
    hourly = prepare_development(output)
    pieces, audits = [], []
    for h in range(1, 25):
        frame = weather_features(hourly, h)
        for year in [2021, 2022, 2023]:
            path = directory / f"{year}_h{h:02}.parquet"
            if path.exists():
                pieces.append(pd.read_parquet(path))
                continue
            training = training_rows(frame, year)
            valid = frame.loc[frame.year.eq(year)]
            rows = valid[ROW_COLUMNS].copy()
            rows["control_mw"] = np.nan
            rows["weather_mw"] = np.nan
            with threadpool_limits(limits=1):
                for region, group in training.groupby("region_code", observed=True):
                    mask = valid.region_code.eq(region) & valid.input_eligible
                    for name, features in [
                        ("control_mw", FEATURES),
                        ("weather_mw", [*FEATURES, *WEATHER_FEATURES]),
                    ]:
                        estimator = ridge_pipeline(features, 100).fit(
                            group[features], group.target_load_mw
                        )
                        rows.loc[mask, name] = estimator.predict(valid.loc[mask, features])
            rows.to_parquet(path, index=False)
            audits.append(
                {
                    "horizon": h,
                    "year": year,
                    "training_rows": len(training),
                    "latest_available_label": (
                        training.target_ts_utc.max() + pd.Timedelta(hours=2)
                    ).isoformat(),
                }
            )
            pieces.append(rows)
    rows = pd.concat(pieces, ignore_index=True)
    write_json_atomic(
        {
            "completed_at": stamp(),
            "scope": "separate lagged-weather challenger; matched training and evaluation rows",
            "load_allowance_hours": 2,
            "weather_delay_hours": 48,
            "alpha": 100,
            "control_primary_wape_percent": primary_score(rows, "control_mw"),
            "weather_primary_wape_percent": primary_score(rows, "weather_mw"),
            "paired_95_ci": paired_bootstrap(rows, "weather_mw", "control_mw"),
            "audits": audits,
            "eligible_for_core_release": False,
        },
        directory / "comparison.json",
    )
