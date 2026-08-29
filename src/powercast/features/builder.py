"""Build the leakage-safe v1 multi-horizon feature matrix."""

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.features.contract import (
    ForecastContract,
    audit_feature_readiness,
    build_forecast_index,
)

DEFAULT_SPEC_PATH = Path("configs/feature_spec_v1.yaml")
ALLOWED_ROLLING_STATISTICS = {"mean", "std", "min", "max"}


class FeatureBuildError(ValueError):
    """Raised when the feature specification or matrix violates its contract."""


@dataclass(frozen=True)
class RollingWindow:
    """One complete-window load summary."""

    hours: int
    statistics: tuple[str, ...]


@dataclass(frozen=True)
class LoadChange:
    """One difference between origin-relative load lags."""

    name: str
    minuend_lag_hours: int
    subtrahend_lag_hours: int


@dataclass(frozen=True)
class FeatureSpec:
    """Versioned v1 feature definitions and artifact locations."""

    name: str
    version: str
    contract_path: Path
    matrix_path: Path
    resolved_spec_path: Path
    provenance_path: Path
    quality_report_path: Path
    primary_key: tuple[str, ...]
    calendar_timezone: str
    include_holiday_name: bool
    cyclic_hour: bool
    cyclic_day_of_year: bool
    include_utc_offset: bool
    include_dst_flag: bool
    origin_load_lags: tuple[int, ...]
    target_load_lags: tuple[int, ...]
    rolling_windows: tuple[RollingWindow, ...]
    load_changes: tuple[LoadChange, ...]
    load_missing_policy: str
    rolling_min_periods: str
    rolling_standard_deviation_ddof: int
    weather_window_hours: int
    weather_statistics: tuple[str, ...]
    weather_change_hours: int
    weather_uses_contract_availability_lag: bool
    future_realized_weather: str
    weather_missing_policy: str
    climatology_enabled: bool
    climatology_statistic: str
    climatology_grouping: tuple[str, ...]
    climatology_vintage: str
    climatology_source_cutoff_rule: str
    climatology_missing_policy: str
    primary_target_quality: tuple[str, ...]
    preserve_ineligible_rows: bool
    feature_completeness_requires_all_values: bool
    development_end_utc: pd.Timestamp
    final_test_end_utc: pd.Timestamp
    case_study_2026_included: bool

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_SPEC_PATH) -> "FeatureSpec":
        """Load the feature specification without deriving model features."""

        with path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        try:
            spec = payload["spec"]
            calendar = payload["calendar"]
            load = payload["load_history"]
            weather = payload["weather_history"]
            climatology = payload["weather_climatology"]
            eligibility = payload["eligibility"]
            experiments = payload["experiments"]
            result = cls(
                name=str(spec["name"]),
                version=str(spec["version"]),
                contract_path=Path(spec["forecast_contract"]),
                matrix_path=Path(spec["matrix_path"]),
                resolved_spec_path=Path(spec["resolved_spec_path"]),
                provenance_path=Path(spec["provenance_path"]),
                quality_report_path=Path(spec["quality_report_path"]),
                primary_key=tuple(str(value) for value in payload["grain"]["primary_key"]),
                calendar_timezone=str(calendar["timezone"]),
                include_holiday_name=bool(calendar["include_holiday_name"]),
                cyclic_hour=bool(calendar["cyclic_hour"]),
                cyclic_day_of_year=bool(calendar["cyclic_day_of_year"]),
                include_utc_offset=bool(calendar["include_utc_offset"]),
                include_dst_flag=bool(calendar["include_dst_flag"]),
                origin_load_lags=tuple(int(value) for value in load["origin_relative_lags_hours"]),
                target_load_lags=tuple(int(value) for value in load["target_relative_lags_hours"]),
                rolling_windows=tuple(
                    RollingWindow(
                        hours=int(item["hours"]),
                        statistics=tuple(str(value) for value in item["statistics"]),
                    )
                    for item in load["rolling_windows"]
                ),
                load_changes=tuple(
                    LoadChange(
                        name=str(item["name"]),
                        minuend_lag_hours=int(item["minuend_origin_lag_hours"]),
                        subtrahend_lag_hours=int(item["subtrahend_origin_lag_hours"]),
                    )
                    for item in load["changes"]
                ),
                load_missing_policy=str(load["missing_policy"]),
                rolling_min_periods=str(load["rolling_min_periods"]),
                rolling_standard_deviation_ddof=int(load["rolling_standard_deviation_ddof"]),
                weather_window_hours=int(weather["rolling_window_hours"]),
                weather_statistics=tuple(str(value) for value in weather["rolling_statistics"]),
                weather_change_hours=int(weather["change_hours"]),
                weather_uses_contract_availability_lag=bool(
                    weather["availability_lag_hours_from_contract"]
                ),
                future_realized_weather=str(weather["future_realized_weather"]),
                weather_missing_policy=str(weather["missing_policy"]),
                climatology_enabled=bool(climatology["enabled"]),
                climatology_statistic=str(climatology["statistic"]),
                climatology_grouping=tuple(str(value) for value in climatology["grouping"]),
                climatology_vintage=str(climatology["vintage"]),
                climatology_source_cutoff_rule=str(climatology["source_cutoff_rule"]),
                climatology_missing_policy=str(climatology["missing_policy"]),
                primary_target_quality=tuple(
                    str(value) for value in eligibility["primary_target_quality"]
                ),
                preserve_ineligible_rows=bool(eligibility["preserve_ineligible_rows"]),
                feature_completeness_requires_all_values=bool(
                    eligibility["feature_completeness_flag_requires_all_values"]
                ),
                development_end_utc=_utc_timestamp(
                    experiments["core_development_end_utc_exclusive"]
                ),
                final_test_end_utc=_utc_timestamp(experiments["final_test_end_utc_exclusive"]),
                case_study_2026_included=bool(experiments["case_study_2026_included"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid feature specification: {path}") from error
        return result

    def validate_against(self, contract: ForecastContract) -> None:
        """Fail if the spec weakens or diverges from the frozen forecast contract."""

        if self.name != "feature_spec_v1" or self.version != "1.0":
            raise FeatureBuildError("The first production feature specification must be v1.0")
        if self.primary_key != ("origin_ts_utc", "horizon_hours"):
            raise FeatureBuildError("Feature-matrix grain must be origin and horizon")
        if self.calendar_timezone != contract.calendar_timezone:
            raise FeatureBuildError("Feature and contract calendar timezones differ")
        if self.development_end_utc != contract.development_end_utc:
            raise FeatureBuildError("Feature development boundary differs from the contract")
        if self.final_test_end_utc != contract.final_test_end_utc:
            raise FeatureBuildError("Feature final-test boundary differs from the contract")
        if self.case_study_2026_included:
            raise FeatureBuildError("The 2026 case study cannot enter the core feature matrix")
        if self.primary_target_quality != contract.fit_quality_statuses:
            raise FeatureBuildError("Primary target-quality policies differ")
        if len(set(self.origin_load_lags)) != len(self.origin_load_lags):
            raise FeatureBuildError("Origin-relative load lags must be unique")
        if len(set(self.target_load_lags)) != len(self.target_load_lags):
            raise FeatureBuildError("Target-relative load lags must be unique")
        if min((*self.origin_load_lags, *self.target_load_lags), default=1) < 1:
            raise FeatureBuildError("Load lags must be positive elapsed hours")
        maximum_requested_lag = max((*self.origin_load_lags, *self.target_load_lags), default=0)
        maximum_window = max((item.hours for item in self.rolling_windows), default=0)
        if max(maximum_requested_lag, maximum_window) > contract.maximum_lookback_hours:
            raise FeatureBuildError("Feature lookback exceeds the frozen warm-up contract")
        for window in self.rolling_windows:
            if window.hours < 1 or not set(window.statistics) <= ALLOWED_ROLLING_STATISTICS:
                raise FeatureBuildError(f"Invalid rolling window: {window}")
        if not set(self.weather_statistics) <= ALLOWED_ROLLING_STATISTICS:
            raise FeatureBuildError("Invalid weather rolling statistic")
        if self.load_missing_policy != "preserve" or self.weather_missing_policy != "preserve":
            raise FeatureBuildError("v1 must preserve missing historical observations")
        if self.rolling_min_periods != "full_window":
            raise FeatureBuildError("v1 rolling load features require complete windows")
        if self.rolling_standard_deviation_ddof != 1:
            raise FeatureBuildError("v1 rolling standard deviations use sample ddof=1")
        if not self.weather_uses_contract_availability_lag:
            raise FeatureBuildError("Weather features must use the contract availability lag")
        if self.future_realized_weather != "prohibited":
            raise FeatureBuildError("Realized future weather is prohibited in feature_spec_v1")
        if self.climatology_statistic != "mean":
            raise FeatureBuildError("v1 supports mean temperature climatology only")
        if self.climatology_grouping != ("local_month_day", "local_hour"):
            raise FeatureBuildError("v1 climatology must use local month-day and hour")
        if self.climatology_vintage != "target_utc_year":
            raise FeatureBuildError("v1 climatology must be frozen by target UTC year")
        if (
            self.climatology_source_cutoff_rule
            != "earliest_origin_for_target_year_minus_weather_availability_lag"
        ):
            raise FeatureBuildError("v1 climatology cutoff does not enforce origin availability")
        if self.climatology_missing_policy != "preserve":
            raise FeatureBuildError("v1 must preserve missing climatology values")
        if not self.preserve_ineligible_rows:
            raise FeatureBuildError("v1 must retain target-ineligible rows")
        if not self.feature_completeness_requires_all_values:
            raise FeatureBuildError(
                "The v1 completeness flag must require every configured feature"
            )
        for path in (
            self.matrix_path,
            self.resolved_spec_path,
            self.provenance_path,
            self.quality_report_path,
        ):
            if "case_study_2026" in path.parts:
                raise FeatureBuildError("Core feature artifacts cannot use case-study paths")


@dataclass
class FeatureBuild:
    """In-memory feature matrix and its inspectable provenance."""

    matrix: pd.DataFrame
    feature_columns: tuple[str, ...]
    metadata_columns: tuple[str, ...]
    provenance: pd.DataFrame
    quality: dict[str, Any]


def _utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError("Feature timestamps must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _calendar_feature_names(spec: FeatureSpec) -> list[str]:
    names = [
        "target_local_hour",
        "target_weekday",
        "target_month",
        "target_day_of_year",
        "target_is_weekend",
        "target_is_public_holiday",
        "target_school_holiday_zone_a",
        "target_school_holiday_zone_b",
        "target_school_holiday_zone_c",
        "target_school_holiday_zone_count",
    ]
    if spec.include_holiday_name:
        names.append("target_public_holiday_name")
    if spec.cyclic_hour:
        names.extend(["target_hour_sin", "target_hour_cos"])
    if spec.cyclic_day_of_year:
        names.extend(["target_day_of_year_sin", "target_day_of_year_cos"])
    if spec.include_utc_offset:
        names.append("target_utc_offset_hours")
    if spec.include_dst_flag:
        names.append("target_is_dst")
    return names


def feature_column_names(spec: FeatureSpec) -> tuple[str, ...]:
    """Resolve the exact predictor allow-list from the versioned spec."""

    names = ["horizon_hours", *_calendar_feature_names(spec)]
    names.extend(f"load_origin_lag_{lag}h_mw" for lag in spec.origin_load_lags)
    names.extend(f"load_target_lag_{lag}h_mw" for lag in spec.target_load_lags)
    for window in spec.rolling_windows:
        names.extend(f"load_roll_{window.hours}h_{stat}_mw" for stat in window.statistics)
    names.extend(change.name for change in spec.load_changes)
    names.append("temperature_latest_available_c")
    names.extend(
        f"temperature_roll_{spec.weather_window_hours}h_{stat}_c"
        for stat in spec.weather_statistics
    )
    names.append(f"temperature_change_{spec.weather_change_hours}h_c")
    if spec.climatology_enabled:
        names.append("temperature_climatology_c")
    if len(names) != len(set(names)):
        raise FeatureBuildError("Feature names must be unique")
    return tuple(names)


def _target_table(
    load: pd.DataFrame,
    calendar: pd.DataFrame,
    contract: ForecastContract,
    spec: FeatureSpec,
    weather: pd.DataFrame,
    *,
    target_start_utc: pd.Timestamp,
    target_end_utc: pd.Timestamp,
) -> pd.DataFrame:
    targets = load.loc[
        load["ts_utc"].ge(target_start_utc) & load["ts_utc"].lt(target_end_utc),
        ["ts_utc", "load_mw", "observation_count", "target_quality_status"],
    ].rename(
        columns={
            "ts_utc": "target_ts_utc",
            "load_mw": "target_load_mw",
            "observation_count": "target_observation_count",
        }
    )
    local = targets["target_ts_utc"].dt.tz_convert(spec.calendar_timezone)
    targets["target_local_date"] = local.dt.date
    targets["target_local_hour"] = local.dt.hour.astype("int8")
    targets["target_weekday"] = local.dt.weekday.astype("int8")
    targets["target_month"] = local.dt.month.astype("int8")
    targets["target_day_of_year"] = local.dt.dayofyear.astype("int16")
    targets["target_is_weekend"] = targets["target_weekday"].ge(5)
    targets["target_local_month_day"] = local.dt.strftime("%m-%d")
    targets["target_year_utc"] = targets["target_ts_utc"].dt.year.astype("int16")
    if spec.include_utc_offset:
        targets["target_utc_offset_hours"] = local.map(
            lambda value: int(value.utcoffset().total_seconds() // 3600)
        ).astype("int8")
    if spec.include_dst_flag:
        targets["target_is_dst"] = local.map(lambda value: bool(value.dst().total_seconds()))

    calendar_values = calendar.copy()
    calendar_values["target_local_date"] = pd.to_datetime(calendar_values.pop("date_local")).dt.date
    targets = targets.merge(
        calendar_values,
        on="target_local_date",
        how="left",
        validate="many_to_one",
    )
    calendar_required = [
        "is_public_holiday",
        "is_school_holiday_zone_a",
        "is_school_holiday_zone_b",
        "is_school_holiday_zone_c",
    ]
    if targets[calendar_required].isna().any().any():
        raise FeatureBuildError("Calendar join left target rows unmatched")
    targets = targets.rename(
        columns={
            "is_public_holiday": "target_is_public_holiday",
            "public_holiday_name": "target_public_holiday_name",
            "is_school_holiday_zone_a": "target_school_holiday_zone_a",
            "is_school_holiday_zone_b": "target_school_holiday_zone_b",
            "is_school_holiday_zone_c": "target_school_holiday_zone_c",
        }
    )
    targets["target_public_holiday_name"] = targets["target_public_holiday_name"].fillna("none")
    zone_columns = [
        "target_school_holiday_zone_a",
        "target_school_holiday_zone_b",
        "target_school_holiday_zone_c",
    ]
    targets["target_school_holiday_zone_count"] = targets[zone_columns].sum(axis=1).astype("int8")
    if spec.cyclic_hour:
        hour_angle = 2 * np.pi * targets["target_local_hour"] / 24
        targets["target_hour_sin"] = np.sin(hour_angle).astype("float32")
        targets["target_hour_cos"] = np.cos(hour_angle).astype("float32")
    if spec.cyclic_day_of_year:
        day_angle = 2 * np.pi * (targets["target_day_of_year"] - 1) / 365.2425
        targets["target_day_of_year_sin"] = np.sin(day_angle).astype("float32")
        targets["target_day_of_year_cos"] = np.cos(day_angle).astype("float32")

    targets["target_period"] = "development_train_pool"
    for fold in contract.folds:
        in_fold = targets["target_ts_utc"].ge(fold.validation_start_utc) & targets[
            "target_ts_utc"
        ].lt(fold.validation_end_utc)
        targets.loc[in_fold, "target_period"] = fold.name
    quality_eligible = targets["target_load_mw"].notna() & targets["target_quality_status"].isin(
        spec.primary_target_quality
    )
    targets["target_is_fit_eligible"] = quality_eligible & targets["target_ts_utc"].lt(
        contract.development_end_utc
    )
    targets["target_is_evaluation_eligible"] = quality_eligible & targets["target_ts_utc"].ge(
        contract.development_end_utc
    )

    if spec.climatology_enabled:
        climatology = _weather_climatology(targets, weather, contract)
        targets = targets.merge(
            climatology,
            on=["target_ts_utc", "target_year_utc"],
            how="left",
            validate="one_to_one",
        )
        targets["temperature_climatology_c"] = targets["temperature_climatology_c"].astype(
            "float32"
        )
    return targets


def _weather_climatology(
    targets: pd.DataFrame,
    weather: pd.DataFrame,
    contract: ForecastContract,
) -> pd.DataFrame:
    weather_values = weather[["ts_utc", "temperature_c"]].copy()
    weather_local = weather_values["ts_utc"].dt.tz_convert(contract.calendar_timezone)
    weather_values["local_month_day"] = weather_local.dt.strftime("%m-%d")
    weather_values["local_hour"] = weather_local.dt.hour.astype("int8")
    pieces: list[pd.DataFrame] = []
    for target_year in sorted(targets["target_year_utc"].unique()):
        year_start = pd.Timestamp(f"{target_year}-01-01T00:00:00Z")
        earliest_origin = year_start - pd.Timedelta(contract.last_horizon_hours, unit="h")
        source_cutoff = earliest_origin - pd.Timedelta(
            contract.weather_availability_lag_hours, unit="h"
        )
        history = weather_values.loc[weather_values["ts_utc"].le(source_cutoff)]
        grouped = (
            history.groupby(["local_month_day", "local_hour"], observed=True)["temperature_c"]
            .mean()
            .rename("temperature_climatology_c")
            .reset_index()
        )
        year_targets = targets.loc[
            targets["target_year_utc"].eq(target_year),
            ["target_ts_utc", "target_year_utc", "target_local_month_day", "target_local_hour"],
        ].merge(
            grouped,
            left_on=["target_local_month_day", "target_local_hour"],
            right_on=["local_month_day", "local_hour"],
            how="left",
            validate="many_to_one",
        )
        year_targets["weather_climatology_cutoff_ts_utc"] = source_cutoff
        pieces.append(
            year_targets[
                [
                    "target_ts_utc",
                    "target_year_utc",
                    "temperature_climatology_c",
                    "weather_climatology_cutoff_ts_utc",
                ]
            ]
        )
    return pd.concat(pieces, ignore_index=True)


def _origin_table(
    origins: pd.DatetimeIndex,
    load: pd.DataFrame,
    weather: pd.DataFrame,
    contract: ForecastContract,
    spec: FeatureSpec,
) -> pd.DataFrame:
    result = pd.DataFrame({"origin_ts_utc": origins})
    load_series = load.set_index("ts_utc")["load_mw"].sort_index()
    for lag in spec.origin_load_lags:
        source_timestamps = origins - pd.Timedelta(lag, unit="h")
        result[f"load_origin_lag_{lag}h_mw"] = load_series.reindex(source_timestamps).to_numpy(
            dtype="float32"
        )
    for window in spec.rolling_windows:
        rolling = load_series.rolling(window.hours, min_periods=window.hours)
        for statistic in window.statistics:
            if statistic == "std":
                values = rolling.std(ddof=spec.rolling_standard_deviation_ddof).shift(1)
            else:
                values = getattr(rolling, statistic)().shift(1)
            result[f"load_roll_{window.hours}h_{statistic}_mw"] = values.reindex(origins).to_numpy(
                dtype="float32"
            )
    for change in spec.load_changes:
        result[change.name] = (
            result[f"load_origin_lag_{change.minuend_lag_hours}h_mw"]
            - result[f"load_origin_lag_{change.subtrahend_lag_hours}h_mw"]
        ).astype("float32")
    result["load_history_cutoff_ts_utc"] = origins - pd.Timedelta(
        contract.load_availability_lag_hours, unit="h"
    )

    weather_series = weather.set_index("ts_utc")["temperature_c"].sort_index()
    weather_cutoff = origins - pd.Timedelta(contract.weather_availability_lag_hours, unit="h")
    result["temperature_latest_available_c"] = weather_series.reindex(weather_cutoff).to_numpy(
        dtype="float32"
    )
    weather_rolling = weather_series.rolling(
        spec.weather_window_hours, min_periods=spec.weather_window_hours
    )
    for statistic in spec.weather_statistics:
        result[f"temperature_roll_{spec.weather_window_hours}h_{statistic}_c"] = (
            getattr(weather_rolling, statistic)().reindex(weather_cutoff).to_numpy(dtype="float32")
        )
    earlier_weather = weather_cutoff - pd.Timedelta(spec.weather_change_hours, unit="h")
    result[f"temperature_change_{spec.weather_change_hours}h_c"] = (
        weather_series.reindex(weather_cutoff).to_numpy()
        - weather_series.reindex(earlier_weather).to_numpy()
    ).astype("float32")
    result["weather_history_cutoff_ts_utc"] = weather_cutoff
    result["max_feature_available_ts_utc"] = origins
    return result


def _add_target_relative_load(
    matrix: pd.DataFrame,
    load: pd.DataFrame,
    contract: ForecastContract,
    spec: FeatureSpec,
) -> None:
    load_series = load.set_index("ts_utc")["load_mw"].sort_index()
    for lag in spec.target_load_lags:
        source_timestamps = matrix["target_ts_utc"] - pd.Timedelta(lag, unit="h")
        available_timestamps = source_timestamps + pd.Timedelta(
            contract.load_availability_lag_hours, unit="h"
        )
        available = available_timestamps.le(matrix["origin_ts_utc"])
        values = load_series.reindex(pd.DatetimeIndex(source_timestamps)).to_numpy(dtype="float32")
        values[~available.to_numpy()] = np.nan
        matrix[f"load_target_lag_{lag}h_mw"] = values
        matrix[f"load_target_lag_{lag}h_is_available"] = available.to_numpy()


def _feature_provenance(spec: FeatureSpec, contract: ForecastContract) -> pd.DataFrame:
    records: list[dict[str, Any]] = []

    def add(
        name: str,
        group: str,
        source: str,
        source_timestamp_rule: str,
        availability_rule: str,
        nullable_reason: str,
    ) -> None:
        records.append(
            {
                "feature_name": name,
                "feature_group": group,
                "source": source,
                "source_timestamp_rule": source_timestamp_rule,
                "availability_rule": availability_rule,
                "nullable_reason": nullable_reason,
                "operational": True,
            }
        )

    add(
        "horizon_hours",
        "forecast_key",
        "forecast contract",
        "target_ts_utc - origin_ts_utc",
        "known at origin",
        "never",
    )
    for name in _calendar_feature_names(spec):
        add(
            name,
            "target_calendar",
            "calendar_day / timezone database",
            "target_ts_utc converted to Europe/Paris",
            "known in advance",
            "never",
        )
    for lag in spec.origin_load_lags:
        add(
            f"load_origin_lag_{lag}h_mw",
            "load_history",
            contract.load_operational_source,
            f"origin_ts_utc - {lag} hours",
            f"source timestamp + {contract.load_availability_lag_hours} hour <= origin",
            "official RTE source gap",
        )
    for lag in spec.target_load_lags:
        add(
            f"load_target_lag_{lag}h_mw",
            "load_history",
            contract.load_operational_source,
            f"target_ts_utc - {lag} hours",
            f"source timestamp + {contract.load_availability_lag_hours} hour <= origin",
            "unavailable at some horizons or official RTE source gap",
        )
    for window in spec.rolling_windows:
        for statistic in window.statistics:
            add(
                f"load_roll_{window.hours}h_{statistic}_mw",
                "load_history",
                contract.load_operational_source,
                f"complete {window.hours}-hour window ending at origin_ts_utc - 1 hour",
                "last source hour + 1 hour = origin",
                "any official RTE source gap inside the full window",
            )
    for change in spec.load_changes:
        add(
            change.name,
            "load_history",
            contract.load_operational_source,
            (f"origin lags {change.minuend_lag_hours} and {change.subtrahend_lag_hours} hours"),
            "both source values available by origin",
            "either source lag is missing",
        )
    add(
        "temperature_latest_available_c",
        "weather_history",
        "Météo-France hourly climatology",
        f"origin_ts_utc - {contract.weather_availability_lag_hours} hours",
        f"source timestamp + {contract.weather_availability_lag_hours} hours = origin",
        "source temperature missing",
    )
    for statistic in spec.weather_statistics:
        add(
            f"temperature_roll_{spec.weather_window_hours}h_{statistic}_c",
            "weather_history",
            "Météo-France hourly climatology",
            (
                f"complete {spec.weather_window_hours}-hour window ending at "
                f"origin_ts_utc - {contract.weather_availability_lag_hours} hours"
            ),
            "all source observations available by origin",
            "any source temperature missing inside the full window",
        )
    add(
        f"temperature_change_{spec.weather_change_hours}h_c",
        "weather_history",
        "Météo-France hourly climatology",
        "latest available temperature minus the value 24 hours earlier",
        "both source observations available by origin",
        "either source temperature missing",
    )
    if spec.climatology_enabled:
        add(
            "temperature_climatology_c",
            "weather_climatology",
            "Météo-France hourly climatology",
            "prior observations grouped by Europe/Paris month-day and hour",
            "annual vintage cutoff is safe for the earliest origin of each target UTC year",
            "no prior observation for local month-day/hour group",
        )
    return pd.DataFrame(records)


def _validate_matrix(
    matrix: pd.DataFrame,
    feature_columns: tuple[str, ...],
    contract: ForecastContract,
    spec: FeatureSpec,
) -> dict[str, int]:
    if matrix.duplicated(list(spec.primary_key)).any():
        raise FeatureBuildError("Feature matrix contains duplicate origin/horizon keys")
    expected_relation = matrix["origin_ts_utc"] + pd.to_timedelta(matrix["horizon_hours"], unit="h")
    if not expected_relation.equals(matrix["target_ts_utc"]):
        raise FeatureBuildError("Target timestamps do not match origin plus horizon")
    if set(matrix["horizon_hours"].unique()) != set(contract.horizons):
        raise FeatureBuildError("Feature matrix does not contain all elapsed horizons")
    if not matrix.groupby("target_ts_utc", observed=True).size().eq(len(contract.horizons)).all():
        raise FeatureBuildError("Each target hour must appear once at every horizon")
    max_availability_violations = int(
        matrix["max_feature_available_ts_utc"].gt(matrix["origin_ts_utc"]).sum()
    )
    load_cutoff_violations = int(
        (
            matrix["load_history_cutoff_ts_utc"]
            + pd.Timedelta(contract.load_availability_lag_hours, unit="h")
        )
        .gt(matrix["origin_ts_utc"])
        .sum()
    )
    weather_cutoff_violations = int(
        (
            matrix["weather_history_cutoff_ts_utc"]
            + pd.Timedelta(contract.weather_availability_lag_hours, unit="h")
        )
        .gt(matrix["origin_ts_utc"])
        .sum()
    )
    climatology_violations = int(
        (
            matrix["weather_climatology_cutoff_ts_utc"]
            + pd.Timedelta(contract.weather_availability_lag_hours, unit="h")
        )
        .gt(matrix["origin_ts_utc"])
        .sum()
    )
    target_lag_violations = 0
    for lag in spec.target_load_lags:
        source = matrix["target_ts_utc"] - pd.Timedelta(lag, unit="h")
        expected_available = (
            source + pd.Timedelta(contract.load_availability_lag_hours, unit="h")
        ).le(matrix["origin_ts_utc"])
        actual_available = matrix[f"load_target_lag_{lag}h_is_available"]
        target_lag_violations += int(expected_available.ne(actual_available).sum())
        target_lag_violations += int(
            matrix.loc[~actual_available, f"load_target_lag_{lag}h_mw"].notna().sum()
        )
    if "target_load_mw" in feature_columns or "target_quality_status" in feature_columns:
        raise FeatureBuildError("Target labels cannot appear in the predictor allow-list")
    violations = {
        "max_feature_available_after_origin": max_availability_violations,
        "load_cutoff_after_origin": load_cutoff_violations,
        "weather_cutoff_after_origin": weather_cutoff_violations,
        "climatology_cutoff_after_origin": climatology_violations,
        "target_lag_availability_mismatch": target_lag_violations,
    }
    if any(violations.values()):
        raise FeatureBuildError(f"Feature availability violations: {violations}")
    if matrix["target_ts_utc"].ge(contract.final_test_end_utc).any():
        raise FeatureBuildError("Feature matrix extends beyond the frozen 2024 benchmark")
    numeric_features = matrix[list(feature_columns)].select_dtypes(include=["number"])
    if np.isinf(numeric_features.to_numpy()).any():
        raise FeatureBuildError("Feature matrix contains infinite numeric values")
    return violations


def build_feature_matrix(
    contract: ForecastContract,
    spec: FeatureSpec,
    *,
    load: pd.DataFrame | None = None,
    weather: pd.DataFrame | None = None,
    calendar: pd.DataFrame | None = None,
    target_start_utc: str | pd.Timestamp | None = None,
    target_end_utc: str | pd.Timestamp | None = None,
) -> FeatureBuild:
    """Construct features using only source timestamps available at each origin."""

    contract.validate()
    spec.validate_against(contract)
    if load is None or weather is None or calendar is None:
        audit_feature_readiness(contract)
    load_values = (
        pd.read_parquet(contract.load_path) if load is None else load.copy()
    ).sort_values("ts_utc", ignore_index=True)
    weather_values = (
        pd.read_parquet(contract.weather_path) if weather is None else weather.copy()
    ).sort_values("ts_utc", ignore_index=True)
    calendar_values = (
        pd.read_parquet(contract.calendar_path) if calendar is None else calendar.copy()
    )

    start = _utc_timestamp(
        contract.modelling_start_utc if target_start_utc is None else target_start_utc
    )
    end = _utc_timestamp(contract.final_test_end_utc if target_end_utc is None else target_end_utc)
    index = build_forecast_index(
        contract,
        target_start_utc=start,
        target_end_utc=end,
    )
    targets = _target_table(
        load_values,
        calendar_values,
        contract,
        spec,
        weather_values,
        target_start_utc=start,
        target_end_utc=end,
    )
    origins = pd.DatetimeIndex(index["origin_ts_utc"].drop_duplicates().sort_values())
    origin_features = _origin_table(origins, load_values, weather_values, contract, spec)
    matrix = index.merge(targets, on="target_ts_utc", how="left", validate="many_to_one")
    matrix = matrix.merge(
        origin_features,
        on="origin_ts_utc",
        how="left",
        validate="many_to_one",
    )
    _add_target_relative_load(matrix, load_values, contract, spec)

    feature_columns = feature_column_names(spec)
    missing_features = sorted(set(feature_columns) - set(matrix.columns))
    if missing_features:
        raise FeatureBuildError(f"Builder did not create configured features: {missing_features}")
    matrix["all_feature_values_present"] = matrix[list(feature_columns)].notna().all(axis=1)
    matrix["feature_spec_version"] = spec.version
    matrix["forecast_contract_version"] = contract.version

    for column in (
        "target_public_holiday_name",
        "target_period",
        "target_quality_status",
        "feature_spec_version",
        "forecast_contract_version",
    ):
        matrix[column] = matrix[column].astype("category")
    matrix["horizon_hours"] = matrix["horizon_hours"].astype("int8")
    matrix["target_load_mw"] = matrix["target_load_mw"].astype("float32")
    matrix = matrix.sort_values(list(spec.primary_key), ignore_index=True)

    availability_violations = _validate_matrix(matrix, feature_columns, contract, spec)
    provenance = _feature_provenance(spec, contract)
    if tuple(provenance["feature_name"]) != feature_columns:
        raise FeatureBuildError("Feature provenance does not match the predictor allow-list")
    metadata_columns = tuple(column for column in matrix if column not in feature_columns)
    missingness = {
        column: {
            "missing_rows": int(matrix[column].isna().sum()),
            "missing_percent": round(100 * float(matrix[column].isna().mean()), 6),
        }
        for column in feature_columns
    }
    unique_targets = matrix.drop_duplicates("target_ts_utc")
    target_quality_distribution = {
        str(key): int(value)
        for key, value in unique_targets["target_quality_status"].value_counts(dropna=False).items()
    }
    target_lag_availability = {
        str(lag): {
            "unavailable_rows": int((~matrix[f"load_target_lag_{lag}h_is_available"]).sum()),
            "unavailable_horizons": sorted(
                int(value)
                for value in matrix.loc[
                    ~matrix[f"load_target_lag_{lag}h_is_available"], "horizon_hours"
                ].unique()
            ),
        }
        for lag in spec.target_load_lags
    }
    quality: dict[str, Any] = {
        "status": "valid",
        "feature_spec": spec.name,
        "feature_spec_version": spec.version,
        "forecast_contract_version": contract.version,
        "grain": list(spec.primary_key),
        "rows": len(matrix),
        "columns": len(matrix.columns),
        "feature_count": len(feature_columns),
        "metadata_column_count": len(metadata_columns),
        "duplicate_primary_keys": int(matrix.duplicated(list(spec.primary_key)).sum()),
        "first_origin_utc": matrix["origin_ts_utc"].min().isoformat(),
        "last_origin_utc": matrix["origin_ts_utc"].max().isoformat(),
        "first_target_utc": matrix["target_ts_utc"].min().isoformat(),
        "last_target_utc": matrix["target_ts_utc"].max().isoformat(),
        "unique_targets": len(unique_targets),
        "horizon_distribution": {
            str(key): int(value)
            for key, value in matrix["horizon_hours"].value_counts().sort_index().items()
        },
        "target_rows": {
            "missing": int(matrix["target_load_mw"].isna().sum()),
            "fit_eligible": int(matrix["target_is_fit_eligible"].sum()),
            "evaluation_eligible": int(matrix["target_is_evaluation_eligible"].sum()),
        },
        "target_hours": {
            "total": len(unique_targets),
            "observed": int(unique_targets["target_load_mw"].notna().sum()),
            "missing": int(unique_targets["target_load_mw"].isna().sum()),
            "fit_eligible": int(unique_targets["target_is_fit_eligible"].sum()),
            "evaluation_eligible": int(unique_targets["target_is_evaluation_eligible"].sum()),
            "quality_distribution": target_quality_distribution,
            "period_distribution": {
                str(key): int(value)
                for key, value in unique_targets["target_period"].value_counts().items()
            },
        },
        "feature_completeness": {
            "all_feature_values_present": int(matrix["all_feature_values_present"].sum()),
            "rows_with_any_missing_feature": int((~matrix["all_feature_values_present"]).sum()),
            "by_feature": missingness,
            "complete_rows_by_horizon": {
                str(key): int(value)
                for key, value in matrix.groupby("horizon_hours", observed=True)[
                    "all_feature_values_present"
                ]
                .sum()
                .items()
            },
        },
        "availability": {
            "violations": availability_violations,
            "target_relative_load_lags": target_lag_availability,
            "maximum_available_timestamp": matrix["max_feature_available_ts_utc"].max().isoformat(),
        },
        "missingness_policy": {
            "target_imputed": False,
            "load_history_imputed": False,
            "weather_imputed": False,
            "missing_features_preserved": True,
        },
        "holdout": {
            "development_end_utc_exclusive": contract.development_end_utc.isoformat(),
            "final_test_end_utc_exclusive": contract.final_test_end_utc.isoformat(),
            "case_study_2026_included": False,
        },
        "feature_columns": list(feature_columns),
        "metadata_columns": list(metadata_columns),
    }
    return FeatureBuild(
        matrix=matrix,
        feature_columns=feature_columns,
        metadata_columns=metadata_columns,
        provenance=provenance,
        quality=quality,
    )


def _write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def write_feature_artifacts(
    build: FeatureBuild,
    contract: ForecastContract,
    spec: FeatureSpec,
    *,
    source_spec_path: Path = DEFAULT_SPEC_PATH,
) -> dict[str, Any]:
    """Write matrix, resolved specification, provenance, and quality atomically."""

    _write_parquet_atomic(build.matrix, spec.matrix_path)
    _write_parquet_atomic(build.provenance, spec.provenance_path)
    spec.resolved_spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec.quality_report_path.parent.mkdir(parents=True, exist_ok=True)
    resolved = {
        "name": spec.name,
        "version": spec.version,
        "generated_at": datetime.now(UTC).isoformat(),
        "forecast_contract_version": contract.version,
        "grain": list(spec.primary_key),
        "feature_columns": list(build.feature_columns),
        "metadata_columns": list(build.metadata_columns),
        "availability_invariant": "available_timestamp <= origin_ts_utc",
        "future_realized_weather_included": False,
        "imputation_performed": False,
        "source_configuration": {
            "feature_spec_yaml": str(source_spec_path),
            "feature_spec_yaml_sha256": sha256_file(source_spec_path),
            "forecast_contract_yaml": str(spec.contract_path),
            "forecast_contract_yaml_sha256": sha256_file(spec.contract_path),
        },
        "implementation": {
            "module": "powercast.features.builder",
            "module_sha256": sha256_file(Path(__file__)),
            "forecast_contract_module_sha256": sha256_file(Path(__file__).with_name("contract.py")),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "pyarrow_version": pa.__version__,
        },
        "canonical_sources": {
            "load": {"path": str(contract.load_path), "sha256": sha256_file(contract.load_path)},
            "weather": {
                "path": str(contract.weather_path),
                "sha256": sha256_file(contract.weather_path),
            },
            "calendar": {
                "path": str(contract.calendar_path),
                "sha256": sha256_file(contract.calendar_path),
            },
        },
        "provenance_path": str(spec.provenance_path),
    }
    write_json_atomic(resolved, spec.resolved_spec_path)
    quality = {
        **build.quality,
        "generated_at": datetime.now(UTC).isoformat(),
        "artifacts": {
            "matrix": {
                "path": str(spec.matrix_path),
                "size_bytes": spec.matrix_path.stat().st_size,
                "sha256": sha256_file(spec.matrix_path),
            },
            "resolved_spec": {
                "path": str(spec.resolved_spec_path),
                "sha256": sha256_file(spec.resolved_spec_path),
            },
            "provenance": {
                "path": str(spec.provenance_path),
                "sha256": sha256_file(spec.provenance_path),
            },
        },
    }
    write_json_atomic(quality, spec.quality_report_path)
    return quality


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build"])
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    spec = FeatureSpec.from_yaml(args.spec)
    contract = ForecastContract.from_yaml(spec.contract_path)
    build = build_feature_matrix(contract, spec)
    quality = write_feature_artifacts(build, contract, spec, source_spec_path=args.spec)
    print(json.dumps(quality, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
