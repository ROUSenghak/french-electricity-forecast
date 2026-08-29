"""Leakage-safe feature contracts and matrix builders."""

from powercast.features.builder import (
    FeatureBuild,
    FeatureBuildError,
    FeatureSpec,
    build_feature_matrix,
    feature_column_names,
    write_feature_artifacts,
)
from powercast.features.contract import (
    FeatureReadinessError,
    ForecastContract,
    ValidationFold,
    audit_feature_readiness,
    available_timestamp,
    build_forecast_index,
    information_is_available,
)

__all__ = [
    "FeatureReadinessError",
    "FeatureBuild",
    "FeatureBuildError",
    "FeatureSpec",
    "ForecastContract",
    "ValidationFold",
    "audit_feature_readiness",
    "available_timestamp",
    "build_forecast_index",
    "build_feature_matrix",
    "feature_column_names",
    "information_is_available",
    "write_feature_artifacts",
]
