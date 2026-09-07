"""Fitted model adapters sharing an explicit feature and timestamp contract."""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.statespace.kalman_filter import (
    MEMORY_NO_FILTERED_COV,
    MEMORY_NO_FORECAST,
    MEMORY_NO_GAIN,
    MEMORY_NO_LIKELIHOOD,
    MEMORY_NO_PREDICTED_COV,
    MEMORY_NO_SMOOTHING,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from powercast.v2.features import FEATURES, NUMERIC


def ridge(alpha):
    return Pipeline(
        [
            (
                "transform",
                ColumnTransformer(
                    [
                        ("numeric", StandardScaler(), NUMERIC),
                        ("region", OneHotEncoder(handle_unknown="error"), ["region_code"]),
                    ],
                    sparse_threshold=1.0,
                ),
            ),
            ("model", Ridge(alpha=float(alpha), solver="lsqr", tol=1e-3)),
        ]
    )


def tree_features(rows, regions):
    result = rows[FEATURES].copy()
    result["region_code"] = pd.Categorical(result.region_code, categories=regions)
    result[NUMERIC] = result[NUMERIC].astype(float)
    return result


def fit_tabular(rows, specification):
    family = specification["family"]
    if rows.empty or not rows.eligible.all():
        raise ValueError("Training requires a nonempty eligible cohort")
    with threadpool_limits(limits=1):
        if family in {"pooled_ridge", "regional_ridge"}:
            groups = (
                rows.groupby("region_code", observed=True)
                if family == "regional_ridge"
                else [("pooled", rows)]
            )
            models = {
                str(key): ridge(specification["alpha"]).fit(group[FEATURES], group.target_load_mw)
                for key, group in groups
            }
            return {"family": family, "models": models}
        if family == "lightgbm":
            from lightgbm import LGBMRegressor

            regions = sorted(rows.region_code.unique())
            totals = rows.groupby("region_code", observed=True).target_load_mw.sum()
            weights = rows.region_code.map(1 / totals).astype(float)
            weights /= weights.mean()
            estimator = LGBMRegressor(
                **specification["parameters"],
                objective="regression_l1",
                n_jobs=2,
                random_state=42,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            estimator.fit(tree_features(rows, regions), rows.target_load_mw, sample_weight=weights)
            return {
                "family": family,
                "model": estimator,
                "regions": regions,
                "training_region_totals": totals.to_dict(),
            }
    raise ValueError(f"Unknown tabular family {family}")


def predict_tabular(model, rows):
    result = np.full(len(rows), np.nan)
    valid = rows.input_eligible.to_numpy(bool)
    if not valid.any():
        return result
    with threadpool_limits(limits=1):
        if model["family"] == "lightgbm":
            result[valid] = model["model"].predict(tree_features(rows.loc[valid], model["regions"]))
        else:
            for key, estimator in model["models"].items():
                mask = valid if key == "pooled" else valid & rows.region_code.eq(key).to_numpy()
                if mask.any():
                    result[mask] = estimator.predict(rows.loc[mask, FEATURES])
    if not np.isfinite(result[valid]).all():
        raise ValueError("Nonfinite prediction on eligible inputs")
    return result


def fit_classical(series, cutoff, specification):
    training = series.loc[series.index + pd.Timedelta(hours=2) <= cutoff]
    mean, scale = float(training.mean()), float(training.std())
    if len(training.dropna()) < 336 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Insufficient classical training history")
    options = {
        "order": tuple(specification["order"]),
        "seasonal_order": tuple(specification["seasonal_order"]),
        "trend": specification["trend"],
        "enforce_stationarity": True,
        "enforce_invertibility": True,
    }
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = SARIMAX((training - mean) / scale, **options)
        fitted = model.fit(disp=False, maxiter=100, low_memory=True)
        if not fitted.mle_retvals.get("converged"):
            fitted = model.fit(
                start_params=fitted.params,
                method="powell",
                disp=False,
                maxiter=100,
                low_memory=True,
            )
    audit = {
        "converged": bool(fitted.mle_retvals.get("converged")),
        "latest_fit_label": training.dropna().index.max().isoformat(),
        "latest_fit_label_available": (
            training.dropna().index.max() + pd.Timedelta(hours=2)
        ).isoformat(),
        "fit_cutoff": cutoff.isoformat(),
        "warnings": sorted({str(w.message) for w in caught}),
    }
    if not audit["converged"]:
        raise ValueError(f"Classical fit did not converge: {audit}")
    return {
        "family": "classical",
        "options": options,
        "parameters": fitted.params.to_numpy(),
        "mean": mean,
        "scale": scale,
        "training": training,
        "audit": audit,
    }


def predict_classical(model, series, origins):
    """Filter causally, then project states at o-2 forward by 3..26 hourly steps."""
    origins = pd.DatetimeIndex(origins)
    if origins.min() < pd.Timestamp(model["audit"]["fit_cutoff"]):
        raise ValueError("Origin predates parameter availability")
    combined = pd.concat([model["training"], series]).groupby(level=0).last().sort_index()
    index = pd.date_range(combined.index.min(), origins.max() - pd.Timedelta(hours=2), freq="h")
    combined = combined.reindex(index)
    with threadpool_limits(limits=1):
        fitted = SARIMAX((combined - model["mean"]) / model["scale"], **model["options"]).filter(
            model["parameters"],
            conserve_memory=(
                MEMORY_NO_FILTERED_COV
                | MEMORY_NO_FORECAST
                | MEMORY_NO_GAIN
                | MEMORY_NO_LIKELIHOOD
                | MEMORY_NO_PREDICTED_COV
                | MEMORY_NO_SMOOTHING
            ),
        )
    positions = index.get_indexer(origins - pd.Timedelta(hours=2))
    if (positions < 0).any():
        raise ValueError("Missing filtered origin state")
    system = fitted.model.ssm
    matrices = {}
    for name in ["transition", "design", "state_intercept", "obs_intercept"]:
        value = system[name]
        if value.ndim > (1 if "intercept" in name else 2):
            if not np.all(value == value[..., :1]):
                raise ValueError("Time-varying classical coefficients unsupported")
            value = value[..., 0]
        matrices[name] = value
    states = fitted.filtered_state[:, positions]
    projection = matrices["design"].copy()
    intercept = np.zeros(matrices["transition"].shape[0])
    result = np.empty((len(origins), 24))
    for step in range(1, 27):
        projection = projection @ matrices["transition"]
        intercept = matrices["transition"] @ intercept + matrices["state_intercept"]
        if step >= 3:
            offset = float((matrices["design"] @ intercept).item()) + float(
                matrices["obs_intercept"][0]
            )
            result[:, step - 3] = ((projection @ states).ravel() + offset) * model["scale"] + model[
                "mean"
            ]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite state-space predictions")
    return result
