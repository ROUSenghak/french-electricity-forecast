import numpy as np
import pandas as pd
import pytest

from powercast.models.chronos2 import forecast


class StepPipeline:
    """Fake Chronos: quantile q at step k is k + q, so alignment is visible."""

    def __init__(self):
        self.inputs = None

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, batch_size):
        self.inputs = inputs
        steps = np.arange(prediction_length, dtype=float)[:, None]
        return [(steps + np.array(quantile_levels))[None] for _ in inputs], None


@pytest.fixture
def hourly():
    times = pd.date_range("2026-01-01", periods=100, freq="h", tz="UTC")
    return pd.concat(
        pd.DataFrame({"region_code": r, "target_ts_utc": times, "target_load_mw": np.arange(100.0)})
        for r in ["11", "93"]
    )


def test_context_ends_two_hours_before_origin_and_horizons_align(hourly):
    pipeline = StepPipeline()
    origin = pd.Timestamp("2026-01-03 00:00", tz="UTC")  # Hour 48 of the grid.
    result = forecast(pipeline, hourly, [origin], context_hours=10)

    assert len(pipeline.inputs) == 2
    np.testing.assert_array_equal(pipeline.inputs[0], np.arange(37.0, 47.0))  # ...o-2h.
    assert len(result) == 48
    first = result.loc[result.region_code.eq("11")]
    assert first.target_ts_utc.tolist() == [origin + pd.Timedelta(hours=h) for h in range(1, 25)]
    # Step 2 of the raw forecast is o+1h: the o-1h and o steps are discarded.
    np.testing.assert_allclose(first.prediction_mw, np.arange(2, 26) + 0.5)
    assert (first.lower_mw < first.prediction_mw).all() and (
        first.prediction_mw < first.upper_mw
    ).all()


def test_future_values_and_short_history_are_rejected_or_ignored(hourly):
    origin = pd.Timestamp("2026-01-03 00:00", tz="UTC")
    changed = hourly.copy()
    changed.loc[changed.target_ts_utc.gt(origin - pd.Timedelta(hours=2)), "target_load_mw"] = 1e9
    a, b = StepPipeline(), StepPipeline()
    forecast(a, hourly, [origin], context_hours=10)
    forecast(b, changed, [origin], context_hours=10)
    np.testing.assert_array_equal(a.inputs[0], b.inputs[0])
    with pytest.raises(ValueError, match="context"):
        forecast(StepPipeline(), hourly, [origin], context_hours=48)
