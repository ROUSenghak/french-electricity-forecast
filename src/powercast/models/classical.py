"""Fixed-parameter state-space forecasts with explicit origin availability."""

import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.kalman_filter import (
    MEMORY_NO_FILTERED_COV,
    MEMORY_NO_FORECAST,
    MEMORY_NO_GAIN,
    MEMORY_NO_LIKELIHOOD,
    MEMORY_NO_PREDICTED_COV,
    MEMORY_NO_SMOOTHING,
)
from statsmodels.tsa.statespace.sarimax import SARIMAX


def origin_forecasts(result, source_index, origins, *, mean=0.0, scale=1.0):
    """Forecast o+1..o+24 from the causal filtered state at o-1.

    This vectorizes the time-invariant state-space mean recursion across origins.
    Filtered states use observations through their own timestamp only; smoothed
    states are never used. Tests compare all 24 horizons with statsmodels' public
    get_forecast API, including gaps and an integrated model.
    """
    origins = pd.DatetimeIndex(origins)
    positions = source_index.get_indexer(origins - pd.Timedelta(hours=1))
    if (positions < 0).any():
        raise ValueError("An origin lacks its preceding UTC grid hour")
    system = result.model.ssm
    matrices = {}
    for name in ("transition", "design", "state_intercept", "obs_intercept"):
        value = system[name]
        if value.ndim > (1 if "intercept" in name else 2):
            # SARIMAX expands a constant trend across all timestamps.
            if not np.all(value == value[..., :1]):
                raise ValueError("Only time-invariant models are supported")
            value = value[..., 0]
        matrices[name] = value
    transition = matrices["transition"]
    design = matrices["design"]
    state_intercept = matrices["state_intercept"]
    obs_intercept = float(matrices["obs_intercept"][0])
    states = result.filtered_state[:, positions]
    predictions = np.empty((len(origins), 24))
    # Z T^s projects filtered states without storing 25 future state matrices.
    projection = design.copy()
    intercept_state = np.zeros(transition.shape[0])
    for step in range(1, 26):
        projection = projection @ transition
        intercept_state = transition @ intercept_state + state_intercept
        if step >= 2:
            intercept = float((design @ intercept_state).item()) + obs_intercept
            predictions[:, step - 2] = ((projection @ states).ravel() + intercept) * scale + mean
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite state-space forecasts")
    return predictions


def fit_and_forecast(series, *, fit_origin, origins, specification, maxiter=100):
    """Fit only available labels; filter later observations with fixed parameters."""
    expected = pd.date_range(series.index.min(), series.index.max(), freq="h")
    if not series.index.equals(expected):
        raise ValueError("Preserve the complete ordered UTC-hour grid, including nulls")
    if str(series.index.tz) != "UTC":
        raise ValueError("Load timestamps must be timezone-aware UTC")
    origins = pd.DatetimeIndex(origins)
    if origins.min() < fit_origin:
        raise ValueError("Fitted parameters would be unavailable at an origin")
    training = series.loc[series.index < fit_origin]
    if training.notna().sum() < 336:
        raise ValueError("Insufficient observed training history")
    mean, scale = float(training.mean()), float(training.std())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Training series must have finite positive variation")
    options = {
        "order": tuple(specification["order"]),
        "seasonal_order": tuple(specification["seasonal_order"]),
        "trend": specification["trend"],
        "simple_differencing": False,
        "enforce_stationarity": True,
        "enforce_invertibility": True,
    }
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        model = SARIMAX((training - mean) / scale, **options)
        fitted = model.fit(disp=False, maxiter=maxiter, low_memory=True)
        attempts = [
            {
                "method": "lbfgs",
                "converged": bool(fitted.mle_retvals.get("converged", False)),
                "iterations": int(fitted.mle_retvals.get("iterations", -1)),
                "warnflag": int(fitted.mle_retvals.get("warnflag", -1)),
            }
        ]
        if not attempts[-1]["converged"]:
            # Same likelihood and model: recover numerical line-search failures,
            # without searching model orders or looking at validation errors.
            fitted = model.fit(
                start_params=fitted.params,
                method="powell",
                disp=False,
                maxiter=maxiter,
                low_memory=True,
            )
            attempts.append(
                {
                    "method": "powell",
                    "converged": bool(fitted.mle_retvals.get("converged", False)),
                    "iterations": int(fitted.mle_retvals.get("iterations", -1)),
                    "warnflag": int(fitted.mle_retvals.get("warnflag", -1)),
                }
            )
    fit_seconds = time.perf_counter() - started
    audit = {
        "fit_origin_ts_utc": str(fit_origin),
        "latest_fit_label_ts_utc": str(training.index.max()),
        "latest_fit_label_available_ts_utc": str(training.index.max() + pd.Timedelta(hours=1)),
        "training_grid_hours": len(training),
        "training_observed_hours": int(training.notna().sum()),
        "training_missing_hours": int(training.isna().sum()),
        "fit_seconds": fit_seconds,
        "converged": bool(fitted.mle_retvals.get("converged", False)),
        "iterations": int(fitted.mle_retvals.get("iterations", -1)),
        "optimizer_attempts": attempts,
        "warnings": " | ".join(sorted({str(w.message) for w in recorded})),
        "parameters": dict(zip(fitted.param_names, fitted.params.tolist(), strict=True)),
    }
    if not audit["converged"]:
        # Caller records a failed fit and missing predictions, never a silent fallback.
        return None, audit
    started = time.perf_counter()
    available = series.loc[series.index < origins.max()]
    memory = (
        MEMORY_NO_FILTERED_COV
        | MEMORY_NO_FORECAST
        | MEMORY_NO_GAIN
        | MEMORY_NO_LIKELIHOOD
        | MEMORY_NO_PREDICTED_COV
        | MEMORY_NO_SMOOTHING
    )
    filtered = SARIMAX((available - mean) / scale, **options).filter(
        fitted.params, conserve_memory=memory
    )
    predictions = origin_forecasts(filtered, available.index, origins, mean=mean, scale=scale)
    audit["filter_and_forecast_seconds"] = time.perf_counter() - started
    return predictions, audit
