from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from powercast.features.contract import (
    DEFAULT_CONFIG_PATH,
    FeatureReadinessError,
    ForecastContract,
    audit_feature_readiness,
    available_timestamp,
    build_forecast_index,
    information_is_available,
)


def test_official_forecast_contract_loads() -> None:
    contract = ForecastContract.from_yaml()

    assert contract.canonical_timezone == "UTC"
    assert contract.calendar_timezone == "Europe/Paris"
    assert list(contract.horizons) == list(range(1, 25))
    assert contract.load_availability_lag_hours == 1
    assert contract.weather_availability_lag_hours == 48
    assert contract.future_realized_weather_allowed is False
    assert contract.fit_quality_statuses == ("definitive",)
    assert len(contract.folds) == 4


def test_availability_boundary_is_inclusive_and_future_information_is_rejected() -> None:
    observation = pd.Timestamp("2023-01-01T08:00:00Z")

    assert available_timestamp(observation, 1) == pd.Timestamp("2023-01-01T09:00:00Z")
    assert information_is_available(observation, "2023-01-01T09:00:00Z", 1)
    assert not information_is_available(observation, "2023-01-01T08:59:59Z", 1)
    assert not information_is_available(observation, "2023-01-03T07:59:59Z", 48)
    assert information_is_available(observation, "2023-01-03T08:00:00Z", 48)


def test_target_relative_24_hour_load_lag_is_unavailable_at_horizon_24() -> None:
    origin = pd.Timestamp("2023-01-01T08:00:00Z")
    horizon_23_target = origin + pd.Timedelta(23, unit="h")
    horizon_24_target = origin + pd.Timedelta(24, unit="h")

    assert information_is_available(horizon_23_target - pd.Timedelta(24, unit="h"), origin, 1)
    assert not information_is_available(horizon_24_target - pd.Timedelta(24, unit="h"), origin, 1)


def test_forecast_index_uses_24_elapsed_utc_horizons_across_dst() -> None:
    contract = ForecastContract.from_yaml()
    index = build_forecast_index(
        contract,
        target_start_utc="2023-03-26T00:00:00Z",
        target_end_utc="2023-03-27T00:00:00Z",
    )

    assert len(index) == 24 * 24
    assert index.groupby("target_ts_utc").size().eq(24).all()
    assert (
        (index["target_ts_utc"] - index["origin_ts_utc"])
        .eq(pd.to_timedelta(index["horizon_hours"], unit="h"))
        .all()
    )
    assert str(index["origin_ts_utc"].dt.tz) == "UTC"
    assert str(index["target_ts_utc"].dt.tz) == "UTC"


def test_contract_rejects_realized_future_weather() -> None:
    contract = ForecastContract.from_yaml()

    with pytest.raises(FeatureReadinessError, match="Future realized weather"):
        replace(contract, future_realized_weather_allowed=True).validate()


def test_contract_rejects_target_or_load_imputation() -> None:
    contract = ForecastContract.from_yaml()

    with pytest.raises(FeatureReadinessError, match="preserve target and load-history"):
        replace(contract, impute_load_history=True).validate()


def test_repository_canonical_inputs_are_feature_ready() -> None:
    contract = ForecastContract.from_yaml(DEFAULT_CONFIG_PATH)
    if not all(
        path.exists()
        for path in (contract.load_path, contract.weather_path, contract.calendar_path)
    ):
        pytest.skip("Canonical repository artifacts are not present")

    report = audit_feature_readiness(contract)

    assert report["status"] == "ready_for_feature_engineering"
    assert report["canonical_inputs"]["load"]["rows"] == 78_912
    assert report["canonical_inputs"]["load"]["missing_targets"] == 9
    assert report["canonical_inputs"]["weather"]["missing_temperature"] == 0
    assert report["canonical_inputs"]["calendar"]["missing_required_local_dates"] == 0
    assert report["modelling_key_space"]["unique_target_hours"] == 70_128
    assert report["modelling_key_space"]["forecast_rows_target_by_horizon"] == 1_683_072
    assert report["modelling_key_space"]["development_missing_target_hours"] == 7
    assert report["modelling_key_space"]["final_missing_target_hours"] == 1
    assert report["modelling_key_space"]["final_non_definitive_observed_target_hours"] == 1
    assert report["validation"]["case_study_2026_allowed_for_selection"] is False


def test_forecast_contract_file_is_version_controlled() -> None:
    assert Path("configs/forecast_contract.yaml").is_file()
