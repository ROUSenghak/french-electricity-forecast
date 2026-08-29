"""Forecast-information contract and pre-feature-engineering readiness checks."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from powercast.data.manifest import write_json_atomic

DEFAULT_CONFIG_PATH = Path("configs/forecast_contract.yaml")
DEFAULT_REPORT_PATH = Path("reports/feature_engineering_readiness.json")


class FeatureReadinessError(ValueError):
    """Raised when the information contract or canonical inputs are not feature-ready."""


@dataclass(frozen=True)
class ValidationFold:
    """One expanding-window split defined by target timestamps."""

    name: str
    train_start_utc: pd.Timestamp
    train_end_utc: pd.Timestamp
    validation_start_utc: pd.Timestamp
    validation_end_utc: pd.Timestamp


@dataclass(frozen=True)
class ForecastContract:
    """Versioned, machine-enforceable forecasting information contract."""

    version: str
    canonical_timezone: str
    calendar_timezone: str
    cadence_hours: int
    first_horizon_hours: int
    last_horizon_hours: int
    target_timestamp_semantics: str
    archive_start_utc: pd.Timestamp
    archive_end_utc: pd.Timestamp
    modelling_start_utc: pd.Timestamp
    development_end_utc: pd.Timestamp
    final_test_end_utc: pd.Timestamp
    load_path: Path
    load_availability_lag_hours: int
    load_operational_source: str
    load_historical_vintage: str
    weather_path: Path
    weather_availability_lag_hours: int
    future_realized_weather_allowed: bool
    calendar_path: Path
    calendar_known_in_advance: bool
    calendar_join_rule: str
    maximum_lookback_hours: int
    preserve_missing_inputs: bool
    impute_target: bool
    impute_load_history: bool
    fit_quality_statuses: tuple[str, ...]
    evaluate_quality_statuses: tuple[str, ...]
    missing_target_action: str
    consolidated_target_action: str
    validation_split_key: str
    preprocessing_fit_scope: str
    folds: tuple[ValidationFold, ...]
    case_study_2026_allowed_for_selection: bool
    source_evidence: dict[str, str]
    known_limitations: tuple[str, ...]
    official_sources: dict[str, str]

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_CONFIG_PATH) -> "ForecastContract":
        """Load and validate the versioned contract."""

        with path.open(encoding="utf-8") as stream:
            payload = yaml.safe_load(stream)
        try:
            contract = payload["contract"]
            forecast = payload["forecast"]
            periods = payload["periods"]
            availability = payload["availability"]
            load = availability["load_history"]
            weather = availability["weather_observations"]
            calendar = availability["calendar"]
            readiness = payload["features_readiness"]
            target = payload["target_policy"]
            validation = payload["validation"]
            folds = tuple(
                ValidationFold(
                    name=str(item["name"]),
                    train_start_utc=_utc_timestamp(item["train_start_utc_inclusive"]),
                    train_end_utc=_utc_timestamp(item["train_end_utc_exclusive"]),
                    validation_start_utc=_utc_timestamp(item["validation_start_utc_inclusive"]),
                    validation_end_utc=_utc_timestamp(item["validation_end_utc_exclusive"]),
                )
                for item in validation["folds"]
            )
            result = cls(
                version=str(contract["version"]),
                canonical_timezone=str(contract["canonical_timezone"]),
                calendar_timezone=str(contract["calendar_timezone"]),
                cadence_hours=int(forecast["cadence_hours"]),
                first_horizon_hours=int(forecast["first_horizon_hours"]),
                last_horizon_hours=int(forecast["last_horizon_hours"]),
                target_timestamp_semantics=str(forecast["target_timestamp_semantics"]),
                archive_start_utc=_utc_timestamp(periods["archive_start_utc_inclusive"]),
                archive_end_utc=_utc_timestamp(periods["archive_end_utc_exclusive"]),
                modelling_start_utc=_utc_timestamp(periods["modelling_target_start_utc_inclusive"]),
                development_end_utc=_utc_timestamp(periods["development_target_end_utc_exclusive"]),
                final_test_end_utc=_utc_timestamp(periods["final_test_target_end_utc_exclusive"]),
                load_path=Path(load["canonical_path"]),
                load_availability_lag_hours=int(load["available_lag_after_hour_start_hours"]),
                load_operational_source=str(load["operational_source"]),
                load_historical_vintage=str(load["historical_value_vintage"]),
                weather_path=Path(weather["canonical_path"]),
                weather_availability_lag_hours=int(
                    weather["available_lag_after_observation_hours"]
                ),
                future_realized_weather_allowed=bool(
                    weather["operational_future_realized_weather_allowed"]
                ),
                calendar_path=Path(calendar["canonical_path"]),
                calendar_known_in_advance=bool(calendar["known_in_advance"]),
                calendar_join_rule=str(calendar["join_rule"]),
                maximum_lookback_hours=int(readiness["maximum_candidate_lookback_hours"]),
                preserve_missing_inputs=bool(readiness["preserve_missing_inputs"]),
                impute_target=bool(readiness["impute_target"]),
                impute_load_history=bool(readiness["impute_load_history"]),
                fit_quality_statuses=tuple(str(value) for value in target["fit_quality_statuses"]),
                evaluate_quality_statuses=tuple(
                    str(value) for value in target["evaluate_quality_statuses"]
                ),
                missing_target_action=str(target["missing_target_action"]),
                consolidated_target_action=str(target["consolidated_target_action"]),
                validation_split_key=str(validation["split_key"]),
                preprocessing_fit_scope=str(validation["preprocessing_fit_scope"]),
                folds=folds,
                case_study_2026_allowed_for_selection=bool(
                    payload["external_case_studies"][
                        "case_study_2026_allowed_for_feature_or_model_selection"
                    ]
                ),
                source_evidence={
                    "load": str(load["evidence"]),
                    "weather": str(weather["evidence"]),
                },
                known_limitations=(str(load["limitation"]), str(weather["limitation"])),
                official_sources={
                    str(key): str(value) for key, value in payload["official_sources"].items()
                },
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid forecast contract: {path}") from error
        result.validate()
        return result

    @property
    def horizons(self) -> range:
        """Return configured positive elapsed-hour horizons."""

        return range(self.first_horizon_hours, self.last_horizon_hours + 1)

    def validate(self) -> None:
        """Fail when the contract would permit ambiguous or leaky feature construction."""

        if self.canonical_timezone != "UTC" or self.calendar_timezone != "Europe/Paris":
            raise FeatureReadinessError("Canonical UTC and Europe/Paris calendar time are required")
        if self.cadence_hours != 1:
            raise FeatureReadinessError("v1 requires one forecast origin per elapsed UTC hour")
        if (self.first_horizon_hours, self.last_horizon_hours) != (1, 24):
            raise FeatureReadinessError("v1 requires elapsed horizons 1 through 24")
        if self.target_timestamp_semantics != "start_of_elapsed_utc_hour":
            raise FeatureReadinessError("Target timestamps must label elapsed UTC-hour starts")
        if not (
            self.archive_start_utc
            < self.modelling_start_utc
            < self.development_end_utc
            < self.final_test_end_utc
            <= self.archive_end_utc
        ):
            raise FeatureReadinessError("Archive, development, and final-test periods are invalid")
        if self.load_availability_lag_hours < 1:
            raise FeatureReadinessError("Load cannot be available before its elapsed hour ends")
        if self.load_operational_source != "eco2mix-national-tr":
            raise FeatureReadinessError(
                "Operational load history must come from RTE real-time data"
            )
        if self.weather_availability_lag_hours < 1:
            raise FeatureReadinessError("Weather observation availability needs a positive lag")
        if self.future_realized_weather_allowed:
            raise FeatureReadinessError("Future realized weather is prohibited operationally")
        if not self.calendar_known_in_advance:
            raise FeatureReadinessError("v1 calendar features must be known in advance")
        if self.calendar_join_rule != "convert target UTC timestamp to Europe/Paris local date":
            raise FeatureReadinessError("Calendar joins must derive local date from target UTC")
        if self.maximum_lookback_hours < 336:
            raise FeatureReadinessError("The v1 warm-up must support the candidate 336-hour lag")
        if self.impute_target or self.impute_load_history or not self.preserve_missing_inputs:
            raise FeatureReadinessError("v1 must preserve target and load-history missingness")
        if self.fit_quality_statuses != ("definitive",):
            raise FeatureReadinessError("Primary fitting must use definitive targets only")
        if self.evaluate_quality_statuses != ("definitive",):
            raise FeatureReadinessError("Primary evaluation must use definitive targets only")
        if self.missing_target_action != "retain_row_and_exclude_from_fit_and_metrics":
            raise FeatureReadinessError(
                "Missing targets must remain explicit and metric-ineligible"
            )
        if self.consolidated_target_action != "retain_row_and_exclude_from_primary_benchmark":
            raise FeatureReadinessError(
                "Consolidated targets must stay outside the primary benchmark"
            )
        if self.validation_split_key != "target_ts_utc":
            raise FeatureReadinessError("Temporal folds must be assigned by target_ts_utc")
        if self.preprocessing_fit_scope != "training_targets_only":
            raise FeatureReadinessError("Preprocessing must be fitted on training targets only")
        if self.case_study_2026_allowed_for_selection:
            raise FeatureReadinessError("The 2026 case study cannot select core features or models")
        _validate_folds(self)


def _utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError("Contract timestamps must be timezone-aware")
    return timestamp.tz_convert("UTC")


def _validate_folds(contract: ForecastContract) -> None:
    expected_validation_start = contract.development_end_utc - pd.DateOffset(years=3)
    for index, fold in enumerate(contract.folds):
        if fold.train_start_utc != contract.modelling_start_utc:
            raise FeatureReadinessError(f"Fold {fold.name} does not start training in 2017")
        if fold.train_end_utc != fold.validation_start_utc:
            raise FeatureReadinessError(f"Fold {fold.name} has a train/validation gap or overlap")
        if fold.validation_start_utc != expected_validation_start + pd.DateOffset(years=index):
            raise FeatureReadinessError(f"Fold {fold.name} is not the expected expanding split")
        if fold.validation_end_utc != fold.validation_start_utc + pd.DateOffset(years=1):
            raise FeatureReadinessError(f"Fold {fold.name} validation is not one year")
    if not contract.folds or contract.folds[-1].validation_end_utc != contract.final_test_end_utc:
        raise FeatureReadinessError("The final fold must end at the end of 2024")


def available_timestamp(
    observation_ts: str | pd.Timestamp, availability_lag_hours: int
) -> pd.Timestamp:
    """Return when one observation may first enter an operational feature."""

    if availability_lag_hours < 0:
        raise ValueError("availability_lag_hours cannot be negative")
    return _utc_timestamp(observation_ts) + pd.Timedelta(availability_lag_hours, unit="h")


def information_is_available(
    observation_ts: str | pd.Timestamp,
    origin_ts: str | pd.Timestamp,
    availability_lag_hours: int,
) -> bool:
    """Enforce available_timestamp <= forecast_origin for one observation."""

    return available_timestamp(observation_ts, availability_lag_hours) <= _utc_timestamp(origin_ts)


def build_forecast_index(
    contract: ForecastContract,
    *,
    target_start_utc: str | pd.Timestamp | None = None,
    target_end_utc: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the target/origin/horizon key space without constructing model features."""

    start = _utc_timestamp(
        contract.modelling_start_utc if target_start_utc is None else target_start_utc
    )
    end = _utc_timestamp(contract.final_test_end_utc if target_end_utc is None else target_end_utc)
    if start < contract.modelling_start_utc or end > contract.final_test_end_utc or start >= end:
        raise ValueError("Forecast-index targets must stay inside the modelling period")
    target_index = pd.date_range(start, end, freq="h", inclusive="left")
    index = pd.MultiIndex.from_product(
        [target_index, contract.horizons], names=["target_ts_utc", "horizon_hours"]
    ).to_frame(index=False)
    index["origin_ts_utc"] = index["target_ts_utc"] - pd.to_timedelta(
        index["horizon_hours"], unit="h"
    )
    return index[["origin_ts_utc", "horizon_hours", "target_ts_utc"]].sort_values(
        ["origin_ts_utc", "horizon_hours"], ignore_index=True
    )


def _validate_hourly_table(
    frame: pd.DataFrame,
    *,
    name: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> None:
    if "ts_utc" not in frame:
        raise FeatureReadinessError(f"{name} has no ts_utc column")
    if not isinstance(frame["ts_utc"].dtype, pd.DatetimeTZDtype):
        raise FeatureReadinessError(f"{name}.ts_utc is not timezone-aware")
    if str(frame["ts_utc"].dt.tz) != "UTC":
        raise FeatureReadinessError(f"{name}.ts_utc is not UTC")
    if frame["ts_utc"].duplicated().any():
        raise FeatureReadinessError(f"{name} contains duplicate UTC timestamps")
    expected = pd.date_range(start, end, freq="h", inclusive="left")
    if not frame["ts_utc"].reset_index(drop=True).equals(pd.Series(expected, name="ts_utc")):
        raise FeatureReadinessError(f"{name} does not match the complete expected hourly grid")


def audit_feature_readiness(contract: ForecastContract) -> dict[str, Any]:
    """Validate canonical inputs and return machine-readable pre-feature evidence."""

    for path in (contract.load_path, contract.weather_path, contract.calendar_path):
        if not path.exists():
            raise FileNotFoundError(f"Required canonical artifact is missing: {path}")
        if "case_study_2026" in path.parts:
            raise FeatureReadinessError("Core feature inputs cannot use 2026 case-study artifacts")

    load = pd.read_parquet(contract.load_path).sort_values("ts_utc").reset_index(drop=True)
    weather = pd.read_parquet(contract.weather_path).sort_values("ts_utc").reset_index(drop=True)
    calendar = pd.read_parquet(contract.calendar_path)
    _validate_hourly_table(
        load,
        name="load_hourly",
        start=contract.archive_start_utc,
        end=contract.archive_end_utc,
    )
    _validate_hourly_table(
        weather,
        name="weather_fr_hourly",
        start=contract.archive_start_utc,
        end=contract.archive_end_utc,
    )
    if not load["ts_utc"].equals(weather["ts_utc"]):
        raise FeatureReadinessError("Load and national weather UTC grids differ")
    if weather["temperature_c"].isna().any():
        raise FeatureReadinessError("National weather contains missing temperatures")
    if calendar["date_local"].duplicated().any():
        raise FeatureReadinessError("calendar_day contains duplicate local dates")

    target_mask = load["ts_utc"].ge(contract.modelling_start_utc) & load["ts_utc"].lt(
        contract.final_test_end_utc
    )
    modelling_targets = load.loc[target_mask].copy()
    expected_local_dates = set(
        modelling_targets["ts_utc"].dt.tz_convert(contract.calendar_timezone).dt.date
    )
    actual_local_dates = set(pd.to_datetime(calendar["date_local"]).dt.date)
    missing_calendar_dates = sorted(expected_local_dates - actual_local_dates)
    if missing_calendar_dates:
        raise FeatureReadinessError(
            f"calendar_day does not cover target local dates: {missing_calendar_dates[:5]}"
        )

    earliest_origin = contract.modelling_start_utc - pd.Timedelta(
        contract.last_horizon_hours, unit="h"
    )
    required_history_start = earliest_origin - pd.Timedelta(
        contract.maximum_lookback_hours, unit="h"
    )
    if required_history_start < contract.archive_start_utc:
        raise FeatureReadinessError("The warm-up archive is too short for the maximum lookback")

    development = modelling_targets.loc[
        modelling_targets["ts_utc"].lt(contract.development_end_utc)
    ]
    final_test = modelling_targets.loc[modelling_targets["ts_utc"].ge(contract.development_end_utc)]
    fit_eligible = development["load_mw"].notna() & development["target_quality_status"].isin(
        contract.fit_quality_statuses
    )
    evaluation_eligible = final_test["load_mw"].notna() & final_test["target_quality_status"].isin(
        contract.evaluate_quality_statuses
    )
    horizon_count = len(contract.horizons)

    report: dict[str, Any] = {
        "status": "ready_for_feature_engineering",
        "contract_version": contract.version,
        "forecast_contract": {
            "canonical_timezone": contract.canonical_timezone,
            "calendar_timezone": contract.calendar_timezone,
            "cadence_hours": contract.cadence_hours,
            "horizons_elapsed_hours": [
                contract.first_horizon_hours,
                contract.last_horizon_hours,
            ],
            "target_timestamp_semantics": contract.target_timestamp_semantics,
            "validation_split_key": contract.validation_split_key,
        },
        "canonical_inputs": {
            "load": {
                "path": str(contract.load_path),
                "rows": len(load),
                "missing_targets": int(load["load_mw"].isna().sum()),
                "duplicate_timestamps": int(load["ts_utc"].duplicated().sum()),
                "quality_status_distribution": {
                    str(key): int(value)
                    for key, value in load["target_quality_status"].value_counts().items()
                },
            },
            "weather": {
                "path": str(contract.weather_path),
                "rows": len(weather),
                "missing_temperature": int(weather["temperature_c"].isna().sum()),
                "minimum_station_count": int(weather["station_count"].min()),
                "duplicate_timestamps": int(weather["ts_utc"].duplicated().sum()),
            },
            "calendar": {
                "path": str(contract.calendar_path),
                "rows": len(calendar),
                "missing_required_local_dates": len(missing_calendar_dates),
            },
        },
        "modelling_key_space": {
            "unique_target_hours": len(modelling_targets),
            "forecast_rows_target_by_horizon": len(modelling_targets) * horizon_count,
            "first_origin_utc": earliest_origin.isoformat(),
            "last_origin_utc": (
                contract.final_test_end_utc - pd.Timedelta(2, unit="h")
            ).isoformat(),
            "development_target_hours": len(development),
            "development_fit_eligible_target_hours": int(fit_eligible.sum()),
            "development_missing_target_hours": int(development["load_mw"].isna().sum()),
            "final_test_target_hours": len(final_test),
            "final_evaluation_eligible_target_hours": int(evaluation_eligible.sum()),
            "final_missing_target_hours": int(final_test["load_mw"].isna().sum()),
            "final_non_definitive_observed_target_hours": int(
                (final_test["load_mw"].notna() & ~evaluation_eligible).sum()
            ),
        },
        "availability": {
            "load_history_lag_hours": contract.load_availability_lag_hours,
            "load_operational_source": contract.load_operational_source,
            "historical_load_vintage": contract.load_historical_vintage,
            "weather_observation_lag_hours": contract.weather_availability_lag_hours,
            "future_realized_weather_operationally_allowed": (
                contract.future_realized_weather_allowed
            ),
            "calendar_known_in_advance": contract.calendar_known_in_advance,
        },
        "missingness": {
            "preserve_missing_inputs": contract.preserve_missing_inputs,
            "target_imputation": contract.impute_target,
            "load_history_imputation": contract.impute_load_history,
        },
        "validation": {
            "preprocessing_fit_scope": contract.preprocessing_fit_scope,
            "folds": [
                {
                    "name": fold.name,
                    "train_start_utc": fold.train_start_utc.isoformat(),
                    "train_end_utc": fold.train_end_utc.isoformat(),
                    "validation_start_utc": fold.validation_start_utc.isoformat(),
                    "validation_end_utc": fold.validation_end_utc.isoformat(),
                }
                for fold in contract.folds
            ],
            "case_study_2026_allowed_for_selection": (
                contract.case_study_2026_allowed_for_selection
            ),
        },
        "source_evidence": contract.source_evidence,
        "known_limitations": list(contract.known_limitations),
        "official_sources": contract.official_sources,
    }
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    contract = ForecastContract.from_yaml(args.config)
    report = audit_feature_readiness(contract)
    write_json_atomic(report, args.report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
