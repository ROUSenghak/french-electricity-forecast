"""Regional preparation and features extracted from the development notebook.

Only the frozen 2017--2023 regional source files are opened. Raw observations,
DST quarantine rules, station mapping and missingness retain notebook 04 semantics.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from powercast.data.manifest import sha256_file

DEVELOPMENT_END = pd.Timestamp("2024-01-01T00:00:00Z")


def load_regional_frame(root: Path, config_path: Path):
    """Read verified development inputs and return features, quality and lineage."""
    with config_path.open() as source:
        experiment = yaml.safe_load(source)
    if experiment["periods"]["protected_2024_opened"] is not False:
        raise ValueError("2024 must remain protected")
    if (
        pd.Timestamp(experiment["periods"]["development_target_end_utc_exclusive"])
        != DEVELOPMENT_END
    ):
        raise ValueError("Regional development must stop before 2024")
    availability = experiment["availability"]
    if availability["regional_load_history"]["available_lag_after_hour_start_hours"] != 1:
        raise ValueError("Load availability must be one hour")
    if availability["regional_load_history"]["imputation_allowed"]:
        raise ValueError("Load imputation is prohibited")
    if availability["regional_weather_observations"]["available_lag_after_observation_hours"] != 48:
        raise ValueError("Weather availability must be 48 hours")
    if availability["regional_weather_observations"]["future_realized_weather_allowed"]:
        raise ValueError("Future realized weather is prohibited")
    ROOT = root
    EXPERIMENT = experiment
    DEVELOPMENT_START = pd.Timestamp("2017-01-01T00:00:00Z")
    REGION_TO_STATION = {
        str(k): str(v) for k, v in experiment["regions"]["station_by_region"].items()
    }
    REGION_TO_SCHOOL_ZONE = {
        str(k): str(v) for k, v in experiment["regions"]["school_zone_by_region"].items()
    }
    REGION_CODES = sorted(REGION_TO_STATION)

    RTE_REGIONAL_DIRECTORY = ROOT / "data/raw/rte_regional"

    rte_paths = []

    for candidate in sorted(RTE_REGIONAL_DIRECTORY.glob("eco2mix-regional-cons-def_*.csv")):
        start_year = int(candidate.stem.rsplit("_", 2)[-2][:4])
        if 2017 <= start_year <= 2023:
            rte_paths.append(candidate)

    assert len(rte_paths) == 7

    assert {int(path.stem.rsplit("_", 2)[-2][:4]) for path in rte_paths} == set(range(2017, 2024))

    rte_frames = []

    source_hashes = {}

    for rte_path in rte_paths:
        metadata_path = rte_path.with_suffix(".metadata.json")
        metadata = json.loads(metadata_path.read_text())
        file_hash = sha256_file(rte_path)
        if metadata["sha256"] != file_hash:
            raise ValueError(
                f"Source checksum mismatch: {rte_path}. "
                "Ensure cloud-managed files are downloaded locally; do not edit raw metadata."
            )
        source_hashes[str(rte_path.relative_to(ROOT))] = file_hash
        frame = pd.read_csv(
            rte_path,
            usecols=[
                "code_insee_region",
                "libelle_region",
                "nature",
                "date",
                "heure",
                "date_heure",
                "consommation",
            ],
            dtype={"code_insee_region": "string", "date": "string", "heure": "string"},
        )
        rte_frames.append(frame)

    regional_raw = pd.concat(rte_frames, ignore_index=True)

    regional_raw["region_code"] = regional_raw["code_insee_region"].str.zfill(2)

    regional_raw["load_mw"] = pd.to_numeric(regional_raw["consommation"], errors="coerce")

    regional_raw["ts_utc"] = pd.to_datetime(regional_raw["date_heure"], utc=True, errors="coerce")

    assert set(regional_raw["region_code"]) == set(REGION_CODES)

    assert regional_raw["load_mw"].notna().all() and regional_raw["load_mw"].ge(0).all()

    assert regional_raw["ts_utc"].notna().all()

    assert regional_raw["nature"].eq("Données définitives").all()

    assert regional_raw["ts_utc"].max() < DEVELOPMENT_END

    source_local = regional_raw["ts_utc"].dt.tz_convert("Europe/Paris")

    label_matches_utc = regional_raw["date"].eq(
        source_local.dt.strftime("%Y-%m-%d")
    ) & regional_raw["heure"].eq(source_local.dt.strftime("%H:%M"))

    dst_quarantine = regional_raw.loc[~label_matches_utc].copy()

    assert len(dst_quarantine) == 168

    assert dst_quarantine["date"].str.slice(5, 7).eq("03").all()

    regional_valid = regional_raw.loc[label_matches_utc].copy()

    assert not regional_valid.duplicated(["region_code", "ts_utc"]).any()

    region_names = (
        regional_valid[["region_code", "libelle_region"]]
        .drop_duplicates()
        .set_index("region_code")["libelle_region"]
        .to_dict()
    )

    regional_valid["ts_utc"] = regional_valid["ts_utc"].dt.floor("h")

    regional_observed = regional_valid.groupby(["region_code", "ts_utc"], as_index=False).agg(
        target_load_mw=("load_mw", "mean"), source_half_hours=("load_mw", "size")
    )

    assert regional_observed["source_half_hours"].eq(2).all()

    development_hours = pd.date_range(
        DEVELOPMENT_START, DEVELOPMENT_END, inclusive="left", freq="h"
    )

    regional_grid = pd.MultiIndex.from_product(
        [REGION_CODES, development_hours], names=["region_code", "target_ts_utc"]
    )

    regional_targets = (
        regional_observed.rename(columns={"ts_utc": "target_ts_utc"})
        .set_index(["region_code", "target_ts_utc"])
        .reindex(regional_grid)
        .reset_index()
    )

    regional_targets["source_half_hours"] = (
        regional_targets["source_half_hours"].fillna(0).astype("int8")
    )

    regional_targets["target_quality_status"] = np.where(
        regional_targets["target_load_mw"].isna(), "missing", "definitive"
    )

    assert len(regional_targets) == 736_128

    assert regional_targets["target_load_mw"].isna().sum() == 84

    assert regional_targets["target_ts_utc"].max() < DEVELOPMENT_END

    assert (
        regional_targets.loc[regional_targets["target_load_mw"].isna(), "target_ts_utc"]
        .dt.month.eq(10)
        .all()
    )

    del regional_raw, regional_valid, rte_frames

    station_weather = pd.read_parquet(
        ROOT / EXPERIMENT["availability"]["regional_weather_observations"]["canonical_path"]
    )

    station_weather["station_id"] = station_weather["station_id"].astype("string")

    station_to_region = {station: region for region, station in REGION_TO_STATION.items()}

    station_weather["region_code"] = station_weather["station_id"].map(station_to_region)

    station_weather = station_weather.loc[
        station_weather["region_code"].notna()
        & station_weather["ts_utc"].ge(DEVELOPMENT_START)
        & station_weather["ts_utc"].lt(DEVELOPMENT_END),
        ["region_code", "ts_utc", "temperature_c"],
    ].rename(columns={"ts_utc": "target_ts_utc"})

    assert len(station_weather) == len(regional_targets)

    assert station_weather["region_code"].nunique() == 12

    assert not station_weather.duplicated(["region_code", "target_ts_utc"]).any()

    assert station_weather["target_ts_utc"].max() < DEVELOPMENT_END

    calendar = pd.read_parquet(ROOT / EXPERIMENT["availability"]["calendar"]["canonical_path"])

    population_path = (
        ROOT / "data/raw/population/insee-dep1-population-annuelle-depreg-1975-2026.xlsx"
    )

    population_frames = []

    for year in range(2017, 2024):
        sheet = pd.read_excel(
            population_path, sheet_name=str(year), header=None, usecols=[1, 4], engine="openpyxl"
        )
        sheet.columns = ["region_code_raw", "annual_mean_population"]
        sheet["region_code"] = (
            pd.to_numeric(sheet["region_code_raw"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .str.zfill(2)
        )
        sheet = sheet.loc[sheet["region_code"].isin(REGION_CODES)].copy()
        sheet["target_year_utc"] = year
        sheet["annual_mean_population"] = pd.to_numeric(
            sheet["annual_mean_population"], errors="coerce"
        )
        population_frames.append(
            sheet[["region_code", "target_year_utc", "annual_mean_population"]]
        )

    regional_population = pd.concat(population_frames, ignore_index=True)

    assert len(regional_population) == 84

    assert not regional_population.duplicated(["region_code", "target_year_utc"]).any()

    assert regional_population["annual_mean_population"].gt(0).all()

    regional_model_frame = regional_targets.merge(
        station_weather, on=["region_code", "target_ts_utc"], validate="one_to_one"
    )

    regional_model_frame["target_ts_paris"] = regional_model_frame["target_ts_utc"].dt.tz_convert(
        "Europe/Paris"
    )

    regional_model_frame["target_local_date"] = regional_model_frame["target_ts_paris"].dt.date

    regional_model_frame["target_year_utc"] = regional_model_frame["target_ts_utc"].dt.year

    regional_model_frame["target_local_hour"] = regional_model_frame["target_ts_paris"].dt.hour

    regional_model_frame["target_weekday"] = regional_model_frame["target_ts_paris"].dt.dayofweek

    regional_model_frame["target_day_of_year"] = regional_model_frame[
        "target_ts_paris"
    ].dt.dayofyear

    regional_model_frame["target_is_weekend"] = regional_model_frame["target_weekday"].ge(5)

    regional_model_frame["target_is_dst"] = regional_model_frame["target_ts_paris"].map(
        lambda value: bool(value.dst())
    )

    regional_model_frame = regional_model_frame.merge(
        calendar, left_on="target_local_date", right_on="date_local", validate="many_to_one"
    )

    regional_model_frame["target_is_public_holiday"] = regional_model_frame["is_public_holiday"]

    regional_model_frame["school_zone"] = regional_model_frame["region_code"].map(
        REGION_TO_SCHOOL_ZONE
    )

    regional_model_frame["target_is_school_holiday"] = False

    for zone, calendar_column in {
        "A": "is_school_holiday_zone_a",
        "B": "is_school_holiday_zone_b",
        "C": "is_school_holiday_zone_c",
    }.items():
        zone_rows = regional_model_frame["school_zone"].eq(zone)
        regional_model_frame.loc[zone_rows, "target_is_school_holiday"] = regional_model_frame.loc[
            zone_rows, calendar_column
        ]

    regional_model_frame = regional_model_frame.merge(
        regional_population, on=["region_code", "target_year_utc"], validate="many_to_one"
    )

    regional_model_frame["target_hour_sin"] = np.sin(
        2 * np.pi * regional_model_frame["target_local_hour"] / 24
    )

    regional_model_frame["target_hour_cos"] = np.cos(
        2 * np.pi * regional_model_frame["target_local_hour"] / 24
    )

    regional_model_frame["target_day_of_year_sin"] = np.sin(
        2 * np.pi * regional_model_frame["target_day_of_year"] / 365.2425
    )

    regional_model_frame["target_day_of_year_cos"] = np.cos(
        2 * np.pi * regional_model_frame["target_day_of_year"] / 365.2425
    )

    regional_model_frame["region_name"] = regional_model_frame["region_code"].map(region_names)

    regional_model_frame = regional_model_frame.sort_values(
        ["region_code", "target_ts_utc"], ignore_index=True
    )

    assert len(regional_model_frame) == len(regional_targets)

    assert regional_model_frame["target_ts_utc"].max() < DEVELOPMENT_END

    assert regional_model_frame["region_code"].nunique() == 12

    assert regional_model_frame["annual_mean_population"].notna().all()

    assert regional_model_frame["target_is_public_holiday"].notna().all()

    assert regional_model_frame["target_is_school_holiday"].notna().all()

    load_group = regional_model_frame.groupby("region_code", sort=False)["target_load_mw"]

    weather_group = regional_model_frame.groupby("region_code", sort=False)["temperature_c"]

    regional_model_frame["load_roll_24h_mean_at_t"] = load_group.transform(
        lambda values: values.rolling(24, min_periods=24).mean()
    )

    regional_model_frame["load_roll_168h_mean_at_t"] = load_group.transform(
        lambda values: values.rolling(168, min_periods=168).mean()
    )

    regional_model_frame["temperature_roll_24h_mean_at_t"] = weather_group.transform(
        lambda values: values.rolling(24, min_periods=24).mean()
    )

    regional_model_frame["temperature_roll_24h_min_at_t"] = weather_group.transform(
        lambda values: values.rolling(24, min_periods=24).min()
    )

    regional_model_frame["temperature_roll_24h_max_at_t"] = weather_group.transform(
        lambda values: values.rolling(24, min_periods=24).max()
    )

    regional_input_audit = pd.DataFrame(
        {
            "gate": [
                "Regions",
                "Development target grid",
                "Observed targets",
                "Target gaps retained",
                "Spring-DST rows quarantined",
                "Population region-years",
                "Latest analytical target",
            ],
            "value": [
                regional_model_frame["region_code"].nunique(),
                len(regional_model_frame),
                regional_model_frame["target_load_mw"].notna().sum(),
                regional_model_frame["target_load_mw"].isna().sum(),
                len(dst_quarantine),
                len(regional_population),
                str(regional_model_frame["target_ts_utc"].max()),
            ],
            "status": ["pass"] * 7,
        }
    )
    for input_path in [
        config_path,
        ROOT / EXPERIMENT["availability"]["regional_weather_observations"]["canonical_path"],
        ROOT / EXPERIMENT["availability"]["calendar"]["canonical_path"],
        population_path,
    ]:
        source_hashes[str(input_path.relative_to(ROOT))] = sha256_file(input_path)
    return regional_model_frame, regional_input_audit, source_hashes
