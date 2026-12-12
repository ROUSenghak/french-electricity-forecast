"""Zero-shot Chronos-2 forecasts under the regional two-hour availability contract.

`chronos-forecasting` is deliberately not in uv.lock: the frozen release verifies the lock,
so the model runs in an overlay (`uv run --with "chronos-forecasting>=2.0,<4" ...`).
"""

import numpy as np
import pandas as pd

AVAILABILITY_HOURS = 2
HORIZONS = 24
QUANTILES = [0.05, 0.5, 0.95]  # Central 90%, the platform's nominal interval coverage.


def forecast(pipeline, hourly, origins, *, context_hours=720, batch_size=256):
    """Median and 90% interval for every region, origin and horizon 1..24.

    The context for origin o ends with the o-2h hourly bin, as in `powercast.v2.features`.
    Chronos predicts o-1h, o, o+1h, ...; the first two steps are dropped so horizon h is o+h.
    Missing hours stay NaN; Chronos-2 masks them instead of us imputing.
    """
    series = hourly.pivot(
        index="target_ts_utc", columns="region_code", values="target_load_mw"
    ).sort_index()
    grid = pd.date_range(series.index.min(), series.index.max(), freq="h")
    series = series.reindex(grid)
    origins = pd.DatetimeIndex(origins)
    ends = origins - pd.Timedelta(hours=AVAILABILITY_HOURS)
    positions = series.index.get_indexer(ends)
    if (positions < context_hours - 1).any():
        raise ValueError("Each origin needs a complete context window inside the hourly grid")
    values = series.to_numpy(np.float32)
    inputs, keys = [], []
    for origin, end in zip(origins, positions, strict=True):
        for column, region in enumerate(series.columns):
            inputs.append(values[end - context_hours + 1 : end + 1, column])
            keys.append((region, origin))
    predicted, _ = pipeline.predict_quantiles(
        inputs=inputs,
        prediction_length=HORIZONS + AVAILABILITY_HOURS,
        quantile_levels=QUANTILES,
        batch_size=batch_size,
    )
    steps = np.stack([np.asarray(q)[0, AVAILABILITY_HOURS:, :] for q in predicted])
    index = pd.DataFrame(keys, columns=["region_code", "origin_ts_utc"])
    result = index.loc[index.index.repeat(HORIZONS)].reset_index(drop=True)
    result["horizon_hours"] = np.tile(np.arange(1, HORIZONS + 1), len(keys))
    for quantile, column in enumerate(["lower_mw", "prediction_mw", "upper_mw"]):
        result[column] = steps[:, :, quantile].ravel()
    result["target_ts_utc"] = result.origin_ts_utc + pd.to_timedelta(result.horizon_hours, "h")
    return result
