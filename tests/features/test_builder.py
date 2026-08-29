import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from powercast.features.builder import (
    FeatureBuildError,
    FeatureSpec,
    build_feature_matrix,
    feature_column_names,
    write_feature_artifacts,
)
from powercast.features.contract import ForecastContract


def _source_frames(
    start: str = "2016-01-01T00:00:00Z",
    end: str = "2017-01-04T00:00:00Z",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    sequence = np.arange(len(hours), dtype="float64")
    load = pd.DataFrame(
        {
            "ts_utc": hours,
            "load_mw": 40_000 + sequence,
            "observation_count": np.full(len(hours), 2, dtype="int16"),
            "target_quality_status": "definitive",
        }
    )
    weather = pd.DataFrame(
        {
            "ts_utc": hours,
            "temperature_c": 10 + np.sin(sequence / 24),
        }
    )
    first_local_date = hours.min().tz_convert("Europe/Paris").date()
    last_local_date = hours.max().tz_convert("Europe/Paris").date()
    local_dates = pd.date_range(first_local_date, last_local_date, freq="D")
    calendar = pd.DataFrame(
        {
            "date_local": local_dates.date,
            "public_holiday_name": None,
            "is_public_holiday": False,
            "is_school_holiday_zone_a": False,
            "is_school_holiday_zone_b": False,
            "is_school_holiday_zone_c": False,
        }
    )
    return load, weather, calendar


@pytest.fixture(scope="module")
def controlled_build():
    contract = ForecastContract.from_yaml()
    spec = FeatureSpec.from_yaml()
    load, weather, calendar = _source_frames()
    result = build_feature_matrix(
        contract,
        spec,
        load=load,
        weather=weather,
        calendar=calendar,
        target_start_utc="2017-01-01T00:00:00Z",
        target_end_utc="2017-01-03T00:00:00Z",
    )
    return contract, spec, result


def test_feature_spec_is_versioned_and_labels_are_not_predictors(controlled_build) -> None:
    _contract, spec, result = controlled_build

    assert spec.name == "feature_spec_v1"
    assert spec.version == "1.0"
    assert result.feature_columns == feature_column_names(spec)
    assert tuple(result.provenance["feature_name"]) == result.feature_columns
    assert "target_load_mw" not in result.feature_columns
    assert "target_quality_status" not in result.feature_columns
    assert set(result.provenance["operational"]) == {True}


def test_matrix_has_reproducible_origin_horizon_grain(controlled_build) -> None:
    contract, spec, result = controlled_build
    matrix = result.matrix

    assert len(matrix) == 48 * 24
    assert not matrix.duplicated(list(spec.primary_key)).any()
    assert matrix.groupby("target_ts_utc", observed=True).size().eq(24).all()
    assert set(matrix["horizon_hours"]) == set(contract.horizons)
    assert (matrix["origin_ts_utc"] + pd.to_timedelta(matrix["horizon_hours"], unit="h")).equals(
        matrix["target_ts_utc"]
    )


def test_every_observational_cutoff_is_available_by_origin(controlled_build) -> None:
    contract, _spec, result = controlled_build
    matrix = result.matrix

    assert matrix["max_feature_available_ts_utc"].le(matrix["origin_ts_utc"]).all()
    assert (
        (
            matrix["load_history_cutoff_ts_utc"]
            + pd.Timedelta(contract.load_availability_lag_hours, unit="h")
        )
        .le(matrix["origin_ts_utc"])
        .all()
    )
    assert (
        (
            matrix["weather_history_cutoff_ts_utc"]
            + pd.Timedelta(contract.weather_availability_lag_hours, unit="h")
        )
        .le(matrix["origin_ts_utc"])
        .all()
    )
    assert (
        (
            matrix["weather_climatology_cutoff_ts_utc"]
            + pd.Timedelta(contract.weather_availability_lag_hours, unit="h")
        )
        .le(matrix["origin_ts_utc"])
        .all()
    )
    assert all(value == 0 for value in result.quality["availability"]["violations"].values())


def test_target_aligned_load_lag_is_masked_when_not_yet_available(controlled_build) -> None:
    _contract, _spec, result = controlled_build
    matrix = result.matrix
    horizon_24 = matrix["horizon_hours"].eq(24)

    assert (~matrix.loc[horizon_24, "load_target_lag_24h_is_available"]).all()
    assert matrix.loc[horizon_24, "load_target_lag_24h_mw"].isna().all()
    assert matrix.loc[~horizon_24, "load_target_lag_24h_is_available"].all()
    assert matrix.loc[~horizon_24, "load_target_lag_24h_mw"].notna().all()


def test_future_load_and_weather_mutations_cannot_change_predictors() -> None:
    contract = ForecastContract.from_yaml()
    spec = FeatureSpec.from_yaml()
    load, weather, calendar = _source_frames()
    build_arguments = {
        "load": load,
        "weather": weather,
        "calendar": calendar,
        "target_start_utc": "2017-01-01T01:00:00Z",
        "target_end_utc": "2017-01-01T02:00:00Z",
    }
    original = build_feature_matrix(contract, spec, **build_arguments).matrix
    origin = pd.Timestamp("2017-01-01T00:00:00Z")
    tainted_load = load.copy()
    tainted_load.loc[tainted_load["ts_utc"].gt(origin), "load_mw"] = 9_999_999
    weather_cutoff = origin - pd.Timedelta(contract.weather_availability_lag_hours, unit="h")
    tainted_weather = weather.copy()
    tainted_weather.loc[tainted_weather["ts_utc"].gt(weather_cutoff), "temperature_c"] = 9_999
    tainted = build_feature_matrix(
        contract,
        spec,
        **{
            **build_arguments,
            "load": tainted_load,
            "weather": tainted_weather,
        },
    ).matrix
    row = original["horizon_hours"].eq(1)

    pd.testing.assert_series_equal(
        original.loc[row, list(feature_column_names(spec))].reset_index(drop=True).iloc[0],
        tainted.loc[row, list(feature_column_names(spec))].reset_index(drop=True).iloc[0],
    )
    assert original.loc[row, "target_load_mw"].iloc[0] != tainted.loc[row, "target_load_mw"].iloc[0]


def test_missing_load_is_preserved_in_target_and_history() -> None:
    contract = ForecastContract.from_yaml()
    spec = FeatureSpec.from_yaml()
    load, weather, calendar = _source_frames()
    missing_target = pd.Timestamp("2017-01-01T01:00:00Z")
    source_gap = pd.Timestamp("2016-12-31T23:00:00Z")
    load.loc[load["ts_utc"].eq(missing_target), ["load_mw", "target_quality_status"]] = [
        np.nan,
        "missing",
    ]
    load.loc[load["ts_utc"].eq(missing_target), "observation_count"] = 0
    load.loc[load["ts_utc"].eq(source_gap), "load_mw"] = np.nan
    result = build_feature_matrix(
        contract,
        spec,
        load=load,
        weather=weather,
        calendar=calendar,
        target_start_utc="2017-01-01T01:00:00Z",
        target_end_utc="2017-01-01T02:00:00Z",
    ).matrix

    assert len(result) == 24
    assert result["target_load_mw"].isna().all()
    assert (~result["target_is_fit_eligible"]).all()
    horizon_1 = result.loc[result["horizon_hours"].eq(1)].iloc[0]
    assert pd.isna(horizon_1["load_origin_lag_1h_mw"])
    assert pd.isna(horizon_1["load_roll_3h_mean_mw"])


def test_repeated_french_dst_hour_remains_two_distinct_utc_targets() -> None:
    contract = ForecastContract.from_yaml()
    spec = FeatureSpec.from_yaml()
    load, weather, calendar = _source_frames("2022-01-01T00:00:00Z", "2023-10-30T00:00:00Z")
    result = build_feature_matrix(
        contract,
        spec,
        load=load,
        weather=weather,
        calendar=calendar,
        target_start_utc="2023-10-29T00:00:00Z",
        target_end_utc="2023-10-29T02:00:00Z",
    ).matrix
    targets = result.drop_duplicates("target_ts_utc").sort_values("target_ts_utc")

    assert targets["target_ts_utc"].tolist() == [
        pd.Timestamp("2023-10-29T00:00:00Z"),
        pd.Timestamp("2023-10-29T01:00:00Z"),
    ]
    assert targets["target_local_hour"].tolist() == [2, 2]
    assert targets["target_utc_offset_hours"].tolist() == [2, 1]
    assert targets["target_is_dst"].tolist() == [True, False]


def test_spec_rejects_realized_2026_case_study_artifact(controlled_build) -> None:
    contract, spec, _result = controlled_build

    with pytest.raises(FeatureBuildError, match="case-study"):
        replace(spec, matrix_path=spec.matrix_path / "case_study_2026").validate_against(contract)


def test_artifacts_record_source_code_runtime_and_checksums(controlled_build, tmp_path) -> None:
    contract, spec, result = controlled_build
    source_directory = tmp_path / "sources"
    source_directory.mkdir()
    load_path = source_directory / "load.parquet"
    weather_path = source_directory / "weather.parquet"
    calendar_path = source_directory / "calendar.parquet"
    for path in (load_path, weather_path, calendar_path):
        path.write_bytes(b"controlled source identity")
    temporary_contract = replace(
        contract,
        load_path=load_path,
        weather_path=weather_path,
        calendar_path=calendar_path,
    )
    temporary_spec = replace(
        spec,
        matrix_path=tmp_path / "artifacts" / "matrix.parquet",
        resolved_spec_path=tmp_path / "artifacts" / "spec.json",
        provenance_path=tmp_path / "artifacts" / "provenance.parquet",
        quality_report_path=tmp_path / "reports" / "quality.json",
    )

    quality = write_feature_artifacts(result, temporary_contract, temporary_spec)
    resolved = json.loads(temporary_spec.resolved_spec_path.read_text())
    persisted_quality = json.loads(temporary_spec.quality_report_path.read_text())

    assert resolved["implementation"]["module"] == "powercast.features.builder"
    assert len(resolved["implementation"]["module_sha256"]) == 64
    assert len(resolved["canonical_sources"]["load"]["sha256"]) == 64
    assert persisted_quality["rows"] == len(result.matrix)
    assert (
        persisted_quality["artifacts"]["matrix"]["sha256"]
        == quality["artifacts"]["matrix"]["sha256"]
    )
