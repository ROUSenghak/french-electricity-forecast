"""Reconcile chart values and prevent hidden gaps or incompatible forecast cohorts."""

import numpy as np
import pandas as pd
import pytest

from powercast.dashboard.perspectives import error_radar, forecast_3d, regional_error_profile


@pytest.fixture
def curves():
    frame = pd.DataFrame(
        {
            "region_code": ["11"] * 24,
            "horizon_hours": range(1, 25),
            "origin_ts_utc": "2023-01-10T00:00:00Z",
            "target_load_mw": 100.0,
            "prediction_mw": 110.0,
            "reference_mw": 95.0,
            "eligible": True,
            "input_eligible": True,
        }
    )
    return frame


def test_3d_preserves_missing_hours_and_separate_observed_trace(curves):
    figure = forecast_3d(curves.drop(index=3), "prediction_mw", "11")
    assert len(figure.data) == 2
    assert len(figure.data[0].z) == 24
    assert np.isnan(figure.data[0].z[3])
    assert figure.data[0].z[0] == 110
    assert figure.data[1].z[0] == 100
    assert figure.data[1].line.dash == "dash"
    assert not figure.data[0].connectgaps
    assert len(forecast_3d(curves, "prediction_mw", "11", observations=False).data) == 1


def test_radar_uses_real_percentages_and_does_not_reward_missing_predictions(curves):
    models = {"prediction_mw": "Candidate", "reference_mw": "Reference"}
    scores = regional_error_profile(curves, models, "eligible")
    local = scores.loc[scores["Region code"].eq("11")]
    assert local["WAPE (%)"].tolist() == [10.0, 5.0]
    assert local["Forecast coverage (%)"].eq(100).all()
    figure = error_radar(scores)
    assert list(figure.data[0].r)[0] == 10
    assert np.isnan(figure.data[0].r[1])  # Missing region is not a perfect score.
    assert figure.layout.polar.radialaxis.range[0] == 0
    assert not figure.data[0].connectgaps and figure.data[0].fill == "none"
    curves.loc[0, "prediction_mw"] = np.nan
    scores = regional_error_profile(curves, models, "eligible")
    local = scores.loc[scores["Region code"].eq("11")]
    assert np.isnan(local["WAPE (%)"].iloc[0])
    assert local["WAPE (%)"].iloc[1] == 5
    assert local["Eligible hours"].tolist() == [24, 24]
    assert local["Forecast coverage (%)"].iloc[0] == pytest.approx(100 * 23 / 24)


def test_unavailable_actual_and_zero_demand_have_no_fabricated_score(curves):
    absent = regional_error_profile(
        curves.drop(index=0), {"prediction_mw": "Candidate"}, "eligible"
    )
    assert np.isnan(absent.iloc[0]["WAPE (%)"])
    assert absent.iloc[0]["Available records"] == 23
    curves.loc[0, "target_load_mw"] = np.nan
    curves.loc[0, "prediction_mw"] = np.nan
    scores = regional_error_profile(curves, {"prediction_mw": "Candidate"}, "eligible")
    assert scores.iloc[0]["Eligible hours"] == 23
    assert scores.iloc[0]["Forecast coverage (%)"] == pytest.approx(100 * 23 / 24)
    curves.target_load_mw = 0
    assert (
        regional_error_profile(curves, {"prediction_mw": "Candidate"}, "eligible")["WAPE (%)"]
        .isna()
        .all()
    )


def test_chart_rejects_mixed_origins_or_duplicates(curves):
    with pytest.raises(ValueError, match="Duplicate"):
        forecast_3d(pd.concat([curves, curves.iloc[:1]]), "prediction_mw", "11")
    curves.loc[0, "origin_ts_utc"] = "2023-01-11T00:00:00Z"
    with pytest.raises(ValueError, match="one forecast origin"):
        forecast_3d(curves, "prediction_mw", "11")
