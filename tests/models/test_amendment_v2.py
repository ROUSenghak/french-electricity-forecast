"""Scientific amendment tests use synthetic observations, never protected targets."""

import json

import numpy as np
import pandas as pd
import pytest

from powercast.v2.amendment import amendment, digest, final_directory, validate_source_status
from powercast.v2.data import aggregate_raw
from powercast.v2.final_audit import sensitivity_report


def boundary():
    return pd.DataFrame(
        {
            "code_insee_region": ["11", "11"],
            "date_heure": ["2024-12-31T23:00:00+00:00", "2024-12-31T23:30:00+00:00"],
            "nature": ["Données consolidées"] * 2,
            "consommation": [100.0, 120.0],
        }
    )


def approval():
    raw = boundary()
    return {
        "exception_keys": list(zip(raw.code_insee_region, raw.date_heure, strict=True)),
        "exception_status": "Données consolidées",
    }


def test_exact_exception_does_not_accept_unknown_keys_statuses_or_duplicates():
    raw = boundary()
    validate_source_status(raw, approval())
    for column, value in [
        ("nature", "Données temps réel"),
        ("code_insee_region", "53"),
        ("date_heure", "2024-12-30T23:00:00Z"),
    ]:
        bad = raw.copy()
        bad.loc[0, column] = value
        with pytest.raises(ValueError, match="exact approved"):
            validate_source_status(bad, approval())
    with pytest.raises(ValueError):
        validate_source_status(pd.concat([raw, raw.iloc[:1]]), approval())
    with pytest.raises(ValueError, match="definitive labels"):
        validate_source_status(raw, None)


def test_quality_is_separate_from_completeness():
    raw = boundary()
    hourly, _ = aggregate_raw(
        raw,
        start="2024-12-31T23:00:00Z",
        end="2025-01-01T00:00:00Z",
        cadence_minutes=30,
        regions=["11"],
    )
    assert hourly.iloc[0].source_status == "consolidated"
    assert hourly.iloc[0].target_quality_status == "complete"
    assert hourly.iloc[0].target_load_mw == 110
    raw.loc[1, "consommation"] = np.nan
    hourly, _ = aggregate_raw(
        raw,
        start="2024-12-31T23:00:00Z",
        end="2025-01-01T00:00:00Z",
        cadence_minutes=30,
        regions=["11"],
    )
    assert hourly.iloc[0].source_status == "consolidated"
    assert hourly.iloc[0].target_quality_status == "missing"


def test_sensitivity_reuses_predictions_and_preserves_failure_denominator(tmp_path):
    times = pd.to_datetime(["2024-12-31T22:00Z", "2024-12-31T23:00Z"])
    rows = pd.DataFrame(
        {
            "region_code": ["11"] * 2,
            "year": [2024] * 2,
            "target_ts_utc": times,
            "origin_ts_utc": times - pd.Timedelta(hours=1),
            "horizon_hours": [1] * 2,
            "eligible": [True] * 2,
            "input_eligible": [True] * 2,
            "target_load_mw": [100.0, 200.0],
            "prediction_mw": [110.0, 240.0],
            "reference_mw": [120.0, 260.0],
            "lower_mw": [90.0, 180.0],
            "upper_mw": [130.0, 270.0],
        }
    )
    pd.DataFrame(
        {
            "region_code": ["11"] * 2,
            "target_ts_utc": times,
            "source_status": ["definitive", "consolidated"],
        }
    ).to_parquet(tmp_path / "hourly_quality.parquet")
    result = sensitivity_report(rows, tmp_path)
    assert result["primary"]["primary_wape_percent"] == pytest.approx(100 * 50 / 300)
    assert result["definitive_only"]["primary_wape_percent"] == 10
    assert result["excluded_forecast_instances"] == 1
    assert result["definitive_only"]["point_metrics"]["input_eligible"] == 2
    assert rows.prediction_mw.tolist() == [110.0, 240.0]
    rows.loc[1, "prediction_mw"] = np.nan
    result = sensitivity_report(rows, tmp_path)
    assert result["definitive_only"]["point_metrics"]["forecast_coverage"] == 0.5
    assert not result["definitive_only"]["gates"]["complete_predictions"]


def test_amendment_identity_rejects_tampering_and_routes_without_opening_targets(tmp_path):
    assert final_directory(tmp_path) == tmp_path / "final_2024"
    value = {"amendment_id": "invalid", "reason": "changed"}
    (tmp_path / "source_quality_amendment_1.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity"):
        amendment(tmp_path)
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})


def test_hourly_quality_audit_reconciles_unique_hours(tmp_path, monkeypatch):
    from powercast.v2 import final_audit

    monkeypatch.setattr(final_audit, "protocol", lambda: {"regions": ["11"]})
    times = pd.date_range("2024-01-01", "2025-01-01", inclusive="left", freq="h", tz="UTC")
    frame = pd.DataFrame(
        {
            "region_code": "11",
            "target_ts_utc": times,
            "target_load_mw": 100.0,
            "source_status": "definitive",
            "source_cadence_minutes": 30,
            "target_quality_status": "complete",
        }
    )
    frame.loc[0, "target_load_mw"] = np.nan
    frame.loc[0, "source_status"] = "missing"
    audit = final_audit.quality_audit(frame, boundary(), {}, tmp_path)
    assert audit["expected_region_hours"] == 8784
    assert audit["observed_region_hours"] == 8783
    assert audit["by_region"] == [{"region_code": "11", "size": 8784, "sum": 8783}]
