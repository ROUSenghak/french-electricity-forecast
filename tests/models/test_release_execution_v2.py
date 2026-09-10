"""Exercise final-stage orchestration with synthetic data; never open protected sources."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from powercast.features.regional import CALENDAR_FEATURES
from powercast.v2 import evidence
from powercast.v2.features import build_features
from powercast.v2.study import ROW_COLUMNS


@pytest.fixture
def synthetic_history():
    frame = pd.MultiIndex.from_product(
        [["11", "53"], pd.date_range("2023-12-01", "2024-01-15", freq="h", tz="UTC")],
        names=["region_code", "target_ts_utc"],
    ).to_frame(index=False)
    frame["target_load_mw"] = 100.0
    for name in CALENDAR_FEATURES:
        frame[name] = 0.0
    return frame


@pytest.mark.parametrize("missing_prediction", [False, True])
def test_final_evaluation_once_and_failed_gates_are_retained(
    tmp_path, monkeypatch, synthetic_history, missing_prediction
):
    spec = {"name": "weekly_naive", "specification": {"family": "weekly_naive"}}
    frozen = {"chosen": spec, "reference": spec}
    (tmp_path / "freeze.json").write_text(json.dumps(frozen))
    monkeypatch.setattr(evidence, "require_freeze", lambda output: frozen)
    history = synthetic_history.loc[synthetic_history.target_ts_utc.lt("2024-01-01")].copy()
    monkeypatch.setattr(evidence, "prepare_development", lambda output: history)
    reads = []

    def final_hourly(output):
        reads.append(output)
        return synthetic_history, {"source_sha256": "synthetic_only"}

    monkeypatch.setattr(evidence, "load_final_hourly", final_hourly)
    seed = pd.concat(
        [build_features(history, h)[ROW_COLUMNS].assign(prediction_mw=100.0) for h in range(1, 25)],
        ignore_index=True,
    )
    monkeypatch.setattr(evidence, "read_predictions", lambda *args: seed)
    if missing_prediction:
        original_predict = evidence.predict_package

        def incomplete(*args, **kwargs):
            rows = original_predict(*args, **kwargs)
            rows.loc[rows.eligible.idxmax(), "prediction_mw"] = np.nan
            return rows

        monkeypatch.setattr(evidence, "predict_package", incomplete)
    decision = evidence.final_evaluation(tmp_path)
    assert decision["primary_wape_percent"] == (None if missing_prediction else 0)
    assert decision["gates"]["complete_predictions"] is not missing_prediction
    if not missing_prediction:
        assert decision["gates"]["no_region_degrades_over_five_percent"]
    assert (
        decision["status"] == "experimental_shadow"
    )  # 100% is outside the declared interval gate.
    assert not decision["retuning_on_2024"]
    assert evidence.final_evaluation(tmp_path) == decision
    assert len(reads) == 1
    json.dumps(decision, allow_nan=False)
    from powercast.v2.report import model_card

    model_card(tmp_path, tmp_path / "reports")
    if missing_prediction:
        assert (
            "unavailable (incomplete forecasts)" in (tmp_path / "reports/model_card.md").read_text()
        )
    reference_path = tmp_path / "final_2024/reference/predictions.parquet"
    reference_path.write_bytes(b"changed final reference")
    with pytest.raises(ValueError, match="reference predictions changed"):
        evidence.final_evaluation(tmp_path)
    assert len(reads) == 1


def test_final_training_resumes_completed_fits_and_rejects_changed_inputs(
    tmp_path, monkeypatch, synthetic_history
):
    calls = []

    def fitting(rows, specification):
        calls.append(len(rows))
        if len(calls) == 3:
            raise RuntimeError("simulated interruption")
        return {"fixture": len(rows)}

    monkeypatch.setattr(evidence, "fit_tabular", fitting)
    spec = {"family": "regional_ridge", "alpha": 100}
    cutoff = pd.Timestamp("2024-01-01T00:00:00Z")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evidence.fit_specification(synthetic_history, spec, cutoff, tmp_path)

    assert len(list((tmp_path / "fits").glob("*.joblib"))) == 2
    package = evidence.fit_specification(synthetic_history, spec, cutoff, tmp_path)
    assert len(calls) == 25  # 24 successful fits and one failed fit; first two were reused.
    assert len(package["models"]) == 24
    assert all(pd.Timestamp(a["latest_label_available"]) <= cutoff for a in package["audits"])
    evidence.fit_specification(synthetic_history, spec, cutoff, tmp_path)
    assert len(calls) == 25
    changed = synthetic_history.copy()
    changed.loc[0, "target_load_mw"] += 1
    with pytest.raises(ValueError, match="checkpoint differs"):
        evidence.fit_specification(changed, spec, cutoff, tmp_path)
    (tmp_path / "fits/1.joblib").write_bytes(b"corrupted checkpoint")
    with pytest.raises(ValueError, match="checkpoint failed checksum"):
        evidence.fit_specification(synthetic_history, spec, cutoff, tmp_path)


def test_final_new_year_context_covers_every_horizon(synthetic_history):
    from powercast.v2.data import evaluation_history
    from powercast.v2.features import FEATURES

    history = evaluation_history(synthetic_history)
    assert history.target_ts_utc.min() == pd.Timestamp("2023-12-23T23:00:00Z")
    context = (
        pd.concat(
            [history, synthetic_history.loc[synthetic_history.target_ts_utc.ge("2024-01-01")]],
            ignore_index=True,
        )
        .sort_values(["region_code", "target_ts_utc"])
        .reset_index(drop=True)
    )
    for h in range(1, 25):
        expected = build_features(synthetic_history, h).loc[
            lambda f: f.target_ts_utc.eq("2024-01-01T00:00:00Z")
        ]
        observed = build_features(context, h).loc[
            lambda f: f.target_ts_utc.eq("2024-01-01T00:00:00Z")
        ]
        assert observed.input_eligible.all()
        pd.testing.assert_frame_equal(
            expected[FEATURES].reset_index(drop=True), observed[FEATURES].reset_index(drop=True)
        )


@pytest.mark.parametrize("consolidated", [0, 24])
def test_metadata_preflight_checks_quality_without_reading_targets(tmp_path, consolidated):
    from powercast.v2.preflight import check_final_source_metadata

    # Only metadata exists: accessing any source CSV would fail this test.
    path = tmp_path / "source.metadata.json"
    path.write_text(
        json.dumps(
            {
                "validation": {
                    "record_count": 100,
                    "source_status_counts": {
                        "Données définitives": 100 - consolidated,
                        "Données consolidées": consolidated,
                    },
                }
            }
        )
    )
    if consolidated:
        with pytest.raises(ValueError, match="definitive-only"):
            check_final_source_metadata(path)
    else:
        assert not check_final_source_metadata(path)["consumption_values_read"]


def test_final_preflight_failure_is_visible_without_final_scores(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from streamlit.testing.v1 import AppTest

    from powercast.api.live import live_router

    (tmp_path / "freeze.json").write_text("{}")
    (tmp_path / "final_2024").mkdir()
    failure = {"reason": "24 consolidated records conflict with the definitive-only loader."}
    (tmp_path / "final_2024/preflight_failure.json").write_text(json.dumps(failure))
    api = FastAPI()
    api.include_router(live_router(tmp_path / "runtime", evidence=tmp_path))
    catalog = TestClient(api).get("/live/research/catalog").json()
    assert catalog["frozen"] and catalog["final_evaluation"] is None
    assert catalog["final_preflight_failure"] == failure
    application = AppTest.from_string(
        "from unittest.mock import patch\n"
        "from powercast.dashboard.live import render_release_research\n"
        f"catalog = {catalog!r}\n"
        "with patch('streamlit.sidebar.radio', return_value='Final evaluation 2024'):\n"
        "    render_release_research(lambda *args: catalog)\n"
    ).run()
    assert not application.exception
    assert "No final scores exist" in application.error[0].value
    assert not application.info  # Must not claim the targets remain unopened.


def test_missing_prediction_not_hidden_by_missing_actual():
    from powercast.v2.metrics import point_scores

    rows = pd.DataFrame(
        {
            "target_load_mw": [100, np.nan],
            "prediction_mw": [100, np.nan],
            "input_eligible": [True, True],
            "eligible": [True, False],
        }
    )
    assert point_scores(rows)["forecast_coverage"] == 0.5
    assert point_scores(rows)["observation_coverage"] == 0.5


def test_cache_and_frozen_evidence_tampering_blocks_evaluation(tmp_path):
    from powercast.data.manifest import sha256_file, write_json_atomic
    from powercast.v2 import features
    from powercast.v2.protocol import DEFAULT_PROTOCOL, require_freeze
    from powercast.v2.study import verify_feature_cache

    directory = tmp_path / "features"
    directory.mkdir()
    hourly = tmp_path / "development_hourly.parquet"
    hourly.write_bytes(b"synthetic checksum fixture")
    for h in range(1, 25):
        (directory / f"h{h:02}.parquet").write_bytes(str(h).encode())
    manifest = {
        "feature_code_sha256": sha256_file(Path(features.__file__)),
        "hourly_sha256": sha256_file(hourly),
        "files": {p.name: sha256_file(p) for p in directory.glob("*.parquet")},
    }
    write_json_atomic(manifest, directory / "manifest.json")
    verify_feature_cache(tmp_path)
    altered = directory / "h01.parquet"
    altered.write_bytes(b"replaced feature cache")
    with pytest.raises(ValueError, match="Feature cache failed checksum"):
        verify_feature_cache(tmp_path)
    evidence_path = tmp_path / "predictions.parquet"
    evidence_path.write_bytes(b"frozen evidence")
    frozen = {
        "protocol_sha256": sha256_file(DEFAULT_PROTOCOL),
        "scientific_code_sha256": {},
        "development_data_sha256": sha256_file(hourly),
        "evidence_sha256": {evidence_path.name: sha256_file(evidence_path)},
    }
    write_json_atomic(frozen, tmp_path / "freeze.json")
    require_freeze(tmp_path)
    evidence_path.write_bytes(b"replaced evidence")
    with pytest.raises(ValueError, match="Frozen development evidence changed"):
        require_freeze(tmp_path)
    hourly.write_bytes(b"replaced hourly data")
    with pytest.raises(ValueError, match="Frozen development data changed"):
        require_freeze(tmp_path)


def test_interval_score_independently_reconciles():
    from powercast.v2.metrics import interval_scores

    rows = pd.DataFrame(
        {"eligible": [True], "lower_mw": [80.0], "upper_mw": [120.0], "target_load_mw": [150.0]}
    )
    result = interval_scores(rows)
    assert result["coverage"] == 0
    assert result["mean_width_mw"] == 40
    assert result["interval_score_mw"] == 40 + 2 / 0.1 * 30


def test_packaging_compares_batch_and_serving_paths(tmp_path, monkeypatch, synthetic_history):
    from powercast.v2 import registry

    output = tmp_path / "study"
    output.mkdir()
    (output / "final_2024").mkdir()
    spec = {"family": "weekly_naive"}
    frozen = {"chosen": {"specification": spec}}
    for path, value in [
        (output / "freeze.json", frozen),
        (output / "protocol.json", {}),
        (output / "final_2024/decision.json", {"status": "experimental_shadow"}),
    ]:
        path.write_text(json.dumps(value))
    monkeypatch.setattr(registry, "require_freeze", lambda output: frozen)
    monkeypatch.setattr(registry, "protocol", lambda: {"regions": ["11", "53"]})
    issue = pd.Timestamp("2024-01-10T00:00:00Z")
    package = {"specification": spec, "models": {}, "audits": [], "fit_cutoff": issue.isoformat()}
    calibration = pd.concat(
        [
            build_features(synthetic_history, h)[ROW_COLUMNS].assign(prediction_mw=100.0)
            for h in range(1, 25)
        ],
        ignore_index=True,
    )
    manifest = registry.package_release(
        package,
        synthetic_history,
        issue,
        calibration,
        calibration_audit={"not_training_residuals": True, "fit_cutoff": "2023-11-01T00:00:00Z"},
        root=tmp_path / "runtime",
        output=output,
    )
    directory = tmp_path / "runtime/registry/releases" / manifest["release_id"]
    assert registry.verify_release(directory)["load_availability_hours"] == 2
    expected = pd.read_parquet(directory / "reference_predictions.parquet")
    assert len(expected) == 48
    assert expected.prediction_mw.eq(100).all()
    assert (directory / "calibration_provenance.json").exists()


def test_dst_repeated_civil_hour_preserves_distinct_utc_observations():
    from powercast.v2.data import aggregate_raw, attach_calendar

    times = pd.date_range("2023-10-29T00:00:00Z", periods=8, freq="15min")
    local = times.tz_convert("Europe/Paris")
    raw = pd.DataFrame(
        {
            "code_insee_region": "11",
            "date_heure": times,
            "date": local.strftime("%Y-%m-%d"),
            "heure": local.strftime("%H:%M"),
            "consommation": 100,
        }
    )
    hourly, audit = aggregate_raw(
        raw,
        start="2023-10-29T00:00:00Z",
        end="2023-10-29T02:00:00Z",
        cadence_minutes=15,
        regions=["11"],
    )
    assert audit["complete_hours"] == 2 and audit["invalid_rows"] == 0
    calendar = pd.DataFrame(
        {
            "date_local": [pd.Timestamp("2023-10-29").date()],
            "is_public_holiday": [False],
            "is_school_holiday_zone_a": [False],
            "is_school_holiday_zone_b": [False],
            "is_school_holiday_zone_c": [False],
        }
    )
    joined = attach_calendar(hourly, calendar)
    assert joined.target_is_dst.tolist() == [True, False]
    assert joined.target_hour_sin.iloc[0] == joined.target_hour_sin.iloc[1]


def test_known_spring_labels_are_quarantined_before_slot_validation():
    from powercast.v2.data import aggregate_raw

    raw = pd.DataFrame(
        {
            "code_insee_region": ["11"] * 4,
            "date_heure": ["2023-03-26T01:00:00Z", "2023-03-26T01:30:00Z"] * 2,
            "date": ["2023-03-26"] * 4,
            "heure": ["03:00", "03:30", "02:00", "02:30"],
            "consommation": [100, 120, 999, 999],
        }
    )
    hourly, audit = aggregate_raw(
        raw,
        start="2023-03-26T01:00:00Z",
        end="2023-03-26T02:00:00Z",
        cadence_minutes=30,
        regions=["11"],
    )
    assert hourly.target_load_mw.iloc[0] == 110
    assert audit["quarantined_nonexistent_civil_rows"] == 2
    assert audit["raw_rows"] == 4
