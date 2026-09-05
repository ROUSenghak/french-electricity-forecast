import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from powercast.models.classical import fit_and_forecast, origin_forecasts


@pytest.mark.parametrize(
    ("options", "params"),
    [
        ({"order": (1, 1, 0)}, [0.6, 1.0]),
        ({"order": (1, 0, 0), "seasonal_order": (1, 0, 0, 24), "trend": "c"}, [0.2, 0.3, 0.5, 1.0]),
    ],
)
def test_vectorized_forecasts_match_public_api_at_every_horizon_with_gaps(options, params):
    hours = pd.date_range("2021-10-01", periods=1000, freq="h", tz="UTC")
    values = pd.Series(10 + np.sin(np.arange(1000) / 24), index=hours)
    values.iloc[[350, 351, 720]] = np.nan
    origins = hours[[350, 352, 721, 900]]
    full = SARIMAX(values, **options).filter(params)
    actual = origin_forecasts(full, values.index, origins)
    for row, origin in enumerate(origins):
        prefix = values.loc[values.index < origin]
        expected = SARIMAX(prefix, **options).filter(params).get_forecast(steps=25)
        np.testing.assert_allclose(actual[row], expected.predicted_mean.iloc[1:], atol=1e-10)
        assert expected.predicted_mean.index[1] == origin + pd.Timedelta(hours=1)
        assert expected.predicted_mean.index[-1] == origin + pd.Timedelta(hours=24)


def test_future_observations_cannot_change_origin_forecast():
    hours = pd.date_range("2021-01-01", periods=600, freq="h", tz="UTC")
    values = pd.Series(np.sin(np.arange(600) / 24), index=hours)
    origin = hours[450]
    original = SARIMAX(values, order=(1, 0, 0)).filter([0.9, 1])
    mutated = values.copy()
    mutated.loc[origin:] = 1e9
    changed = SARIMAX(mutated, order=(1, 0, 0)).filter([0.9, 1])
    np.testing.assert_array_equal(
        origin_forecasts(original, hours, [origin]),
        origin_forecasts(changed, hours, [origin]),
    )


def test_fit_and_state_updates_use_available_information_only():
    hours = pd.date_range("2021-01-01", periods=700, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    series = pd.Series(100 + np.sin(np.arange(700) / 24) + rng.normal(size=700), index=hours)
    series.iloc[400] = np.nan
    arguments = {
        "fit_origin": hours[500],
        "origins": hours[500:510],
        "specification": {"order": [1, 0, 0], "seasonal_order": [0, 0, 0, 0], "trend": "c"},
    }
    before, audit = fit_and_forecast(series, **arguments)
    mutated = series.copy()
    mutated.loc[hours[500] :] = 1e6
    after, changed_audit = fit_and_forecast(mutated, **arguments)
    assert before is not None and after is not None
    np.testing.assert_array_equal(before[0], after[0])
    assert audit["parameters"] == changed_audit["parameters"]
    assert audit["training_missing_hours"] == 1
    assert pd.Timestamp(audit["latest_fit_label_available_ts_utc"]) == hours[500]
    assert series.isna().sum() == 1


def test_classical_rejects_dropped_grid_hours():
    hours = pd.date_range("2021-01-01", periods=700, freq="h", tz="UTC")
    series = pd.Series(np.arange(700), index=hours).drop(hours[10])
    with pytest.raises(ValueError, match="complete ordered"):
        fit_and_forecast(series, fit_origin=hours[500], origins=hours[500:510], specification={})


def test_optimizer_retry_preserves_model_and_training_scope(monkeypatch):
    original_fit = SARIMAX.fit
    calls = []

    def fail_first_fit(self, *args, **kwargs):
        result = original_fit(self, *args, **kwargs)
        calls.append((self.nobs, self.order, kwargs.get("method", "lbfgs")))
        if len(calls) == 1:
            result.mle_retvals["converged"] = False
        return result

    monkeypatch.setattr(SARIMAX, "fit", fail_first_fit)
    hours = pd.date_range("2021-01-01", periods=600, freq="h", tz="UTC")
    rng = np.random.default_rng(6)
    series = pd.Series(100 + rng.normal(size=600), index=hours)
    predictions, audit = fit_and_forecast(
        series,
        fit_origin=hours[500],
        origins=hours[500:510],
        specification={"order": [1, 0, 0], "seasonal_order": [0, 0, 0, 0], "trend": "c"},
    )
    assert predictions is not None and audit["converged"]
    assert calls == [(500, (1, 0, 0), "lbfgs"), (500, (1, 0, 0), "powell")]
    assert [a["converged"] for a in audit["optimizer_attempts"]] == [False, True]
