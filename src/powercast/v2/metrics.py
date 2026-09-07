"""Cohort-preserving metrics, paired block evidence and prequential intervals."""

import numpy as np
import pandas as pd


def point_scores(rows, prediction="prediction_mw"):
    eligible = rows.eligible.astype(bool)
    actual = rows.loc[eligible, "target_load_mw"].to_numpy(float)
    pred = rows.loc[eligible, prediction].to_numpy(float)
    finite = np.isfinite(pred)
    input_eligible = rows.get("input_eligible", eligible).astype(bool)
    forecast_finite = np.isfinite(rows.loc[input_eligible, prediction].to_numpy(float))
    errors = pred[finite] - actual[finite]
    complete = bool(len(actual) and finite.all())
    total = np.abs(actual).sum()
    return {
        "expected": len(rows),
        "eligible": len(actual),
        "input_eligible": int(input_eligible.sum()),
        "predicted": int(forecast_finite.sum()),
        "forecast_coverage": float(forecast_finite.mean()) if len(forecast_finite) else None,
        "observation_coverage": float(np.isfinite(rows.target_load_mw).mean())
        if len(rows)
        else None,
        "mae_mw": float(np.abs(errors).mean()) if complete else None,
        "rmse_mw": float(np.sqrt(np.square(errors).mean())) if complete else None,
        "bias_mw": float(errors.mean()) if complete else None,
        "wape_percent": float(100 * np.abs(errors).sum() / total) if complete and total else None,
    }


def grouped_scores(rows, by, prediction="prediction_mw"):
    result = []
    for key, group in rows.groupby(by, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        result.append({**dict(zip(by, key, strict=True)), **point_scores(group, prediction)})
    return pd.DataFrame(result)


def primary_score(rows, prediction="prediction_mw"):
    scores = grouped_scores(rows, ["region_code", "year"], prediction)
    if scores.empty or scores.wape_percent.isna().any():
        return float("inf")
    return float(scores.wape_percent.mean())


def paired_bootstrap(rows, candidate, reference, *, repetitions=1000, seed=42):
    """Resample paired calendar-week blocks jointly across every region and horizon."""
    data = rows.loc[rows.eligible].copy()
    if data.empty or not np.isfinite(data[[candidate, reference]].to_numpy(float)).all():
        return {"lower_pp": None, "upper_pp": None, "reason": "missing predictions"}
    data["block"] = (
        (pd.to_datetime(data.origin_ts_utc, utc=True) - pd.Timestamp("2020-12-28", tz="UTC"))
        // pd.Timedelta(days=7)
    ).astype(int)
    data["candidate_error"] = (data[candidate] - data.target_load_mw).abs()
    data["reference_error"] = (data[reference] - data.target_load_mw).abs()
    data["actual"] = data.target_load_mw.abs()
    sums = data.groupby(["block", "year", "region_code"], observed=True)[
        ["candidate_error", "reference_error", "actual"]
    ].sum()
    rng = np.random.default_rng(seed)
    blocks = sorted(data.block.unique())
    groups = sorted(set(zip(data.year, data.region_code, strict=True)))
    grid = pd.MultiIndex.from_tuples(
        [(block, year, region) for block in blocks for year, region in groups],
        names=["block", "year", "region_code"],
    )
    cube = sums.reindex(grid, fill_value=0).to_numpy().reshape(len(blocks), len(groups), 3)
    draws = []
    # A week crossing New Year stays intact, including horizons whose targets cross years.
    for _ in range(repetitions * 10):
        sample = cube[rng.integers(len(blocks), size=len(blocks))].sum(axis=0)
        if (sample[:, 2] <= 0).any():
            continue
        draws.append(float(np.mean(100 * (sample[:, 0] - sample[:, 1]) / sample[:, 2])))
        if len(draws) == repetitions:
            break
    if len(draws) != repetitions:
        return {
            "lower_pp": None,
            "upper_pp": None,
            "reason": "insufficient complete block resamples",
        }
    return {
        "lower_pp": float(np.quantile(draws, 0.025)),
        "upper_pp": float(np.quantile(draws, 0.975)),
        "block_days": 7,
        "repetitions": repetitions,
        "interpretation": "candidate minus reference; negative favours candidate",
    }


def add_intervals(predictions, residual_history=None, *, minimum=200, window_days=90):
    """Rolling as-of errors: availability is max(target + 2h, actual retrieval)."""
    result = predictions.copy()
    result["lower_mw"] = np.nan
    result["upper_mw"] = np.nan
    result["calibration_count"] = 0
    history = (
        pd.concat([residual_history, predictions], ignore_index=True)
        if residual_history is not None
        else predictions.copy()
    )
    history = history.loc[history.eligible & np.isfinite(history.prediction_mw)].copy()
    history = history.drop_duplicates(
        ["region_code", "origin_ts_utc", "horizon_hours"], keep="first"
    )
    history["available_at"] = history.target_ts_utc + pd.to_timedelta(2, unit="h")
    if "actual_available_ts_utc" in history:
        actual_available = pd.to_datetime(history.actual_available_ts_utc, utc=True)
        history["available_at"] = pd.concat([history.available_at, actual_available], axis=1).max(
            axis=1
        )
    history["absolute_error"] = (history.prediction_mw - history.target_load_mw).abs()
    residual_groups = dict(tuple(history.groupby(["region_code", "horizon_hours"], observed=True)))
    for (region, horizon), queries in result.groupby(
        ["region_code", "horizon_hours"], observed=True
    ):
        past = residual_groups.get((region, horizon), history.iloc[:0]).sort_values("available_at")
        if past.empty:
            continue
        # Queries participate in the rolling timeline, so even during gaps the 90-day
        # window expires correctly. Multiple observations can arrive in one retrieval.
        query = pd.DataFrame(
            {
                "available_at": queries.origin_ts_utc,
                "absolute_error": np.nan,
                "row_index": queries.index,
            }
        )
        events = past[["available_at", "absolute_error"]].assign(row_index=np.nan)
        timeline = pd.concat([events, query], ignore_index=True)
        timeline["is_query"] = timeline.row_index.notna()
        timeline = timeline.sort_values(["available_at", "is_query"], kind="stable")
        errors = timeline.set_index("available_at").absolute_error
        timeline["radius"] = (
            errors.rolling(f"{window_days}D", min_periods=minimum, closed="right")
            .quantile(0.9, interpolation="higher")
            .to_numpy()
        )
        timeline["count"] = errors.rolling(f"{window_days}D", closed="right").count().to_numpy()
        selected = timeline.loc[timeline.is_query].set_index("row_index").reindex(queries.index)
        result.loc[queries.index, "lower_mw"] = np.maximum(
            0, queries.prediction_mw.to_numpy() - selected.radius.to_numpy()
        )
        result.loc[queries.index, "upper_mw"] = (
            queries.prediction_mw.to_numpy() + selected.radius.to_numpy()
        )
        result.loc[queries.index, "calibration_count"] = (
            selected["count"].fillna(0).to_numpy(dtype=int)
        )
    return result


def interval_scores(rows):
    valid = rows.eligible & np.isfinite(rows[["lower_mw", "upper_mw", "target_load_mw"]]).all(
        axis=1
    )
    frame = rows.loc[valid]
    if frame.empty:
        return {
            "interval_hours": 0,
            "coverage": None,
            "mean_width_mw": None,
            "interval_score_mw": None,
        }
    lower, upper, y = frame.lower_mw, frame.upper_mw, frame.target_load_mw
    width = upper - lower
    score = width + 20 * (lower - y).clip(lower=0) + 20 * (y - upper).clip(lower=0)
    return {
        "interval_hours": len(frame),
        "coverage": float(y.between(lower, upper).mean()),
        "mean_width_mw": float(width.mean()),
        "interval_score_mw": float(score.mean()),
    }


def peak_scores(rows):
    keys = ["region_code", "origin_ts_utc"]
    data = rows.sort_values([*keys, "horizon_hours"]).reset_index(drop=True)
    data["complete_point"] = data.eligible & np.isfinite(data.prediction_mw)
    grouped = data.groupby(keys, observed=True)
    valid = grouped.complete_point.transform("all") & grouped.horizon_hours.transform("size").eq(24)
    valid &= grouped.horizon_hours.transform("nunique").eq(24)
    data = data.loc[valid]
    if data.empty:
        return pd.DataFrame(
            columns=[*keys, "peak_absolute_error_mw", "peak_time_absolute_error_hours"]
        )
    grouped = data.groupby(keys, observed=True)
    actual = data.loc[grouped.target_load_mw.idxmax()].set_index(keys)
    predicted = data.loc[grouped.prediction_mw.idxmax()].set_index(keys)
    result = (
        (predicted.prediction_mw - actual.target_load_mw)
        .abs()
        .rename("peak_absolute_error_mw")
        .to_frame()
    )
    result["peak_time_absolute_error_hours"] = (
        predicted.horizon_hours - actual.horizon_hours
    ).abs()
    return result.reset_index()
