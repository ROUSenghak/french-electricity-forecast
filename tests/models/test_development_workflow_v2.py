"""Recovery and development decisions must not consume protected evaluation data."""

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest

from powercast.v2 import comparison, recovery, study
from powercast.v2.metrics import paired_bootstrap, primary_score


def optuna_fixture(path):
    return optuna.create_study(
        storage=f"sqlite:///{path / 'optuna.sqlite3'}", study_name="fixture", load_if_exists=True
    )


def test_recovery_preserves_results_backup_and_exact_retry(tmp_path):
    search = optuna_fixture(tmp_path)
    first = search.ask()
    first.suggest_int("num_leaves", 15, 63)
    search.tell(first, 3.5)
    interrupted = search.ask()
    interrupted.suggest_float("learning_rate", 0.02, 0.1)
    with recovery.study_owner(tmp_path):
        with pytest.raises(RuntimeError, match="recover-interrupted"):
            recovery.recover_trials(search, tmp_path)
        recovered = recovery.recover_trials(search, tmp_path, recover_interrupted=True)
        assert recovered == [interrupted.number]
        assert recovery.study_status(tmp_path)["state"] == "running"
        assert recovery.recover_trials(search, tmp_path, recover_interrupted=True) == []
    assert search.trials[0].value == 3.5
    assert search.trials[1].state.name == "FAIL"
    retry = search.ask()
    value = retry.suggest_float("learning_rate", 0.02, 0.1)
    assert value == interrupted.params["learning_rate"]
    assert retry.user_attrs["retry_of"] == interrupted.number
    backup = next((tmp_path / "study_backups").glob("*.sqlite3"))
    with sqlite3.connect(backup) as db:
        assert db.execute("SELECT state FROM trials ORDER BY number").fetchall() == [
            ("COMPLETE",),
            ("RUNNING",),
        ]


def test_study_lock_and_interrupted_status(tmp_path):
    with recovery.study_owner(tmp_path):
        with pytest.raises(RuntimeError, match="owns"):
            with recovery.study_owner(tmp_path):
                pass
        assert recovery.study_status(tmp_path)["lock_held"]
    path = tmp_path / "study_status.json"
    value = json.loads(path.read_text())
    value["state"] = "running"
    path.write_text(json.dumps(value))
    assert recovery.study_status(tmp_path)["state"] == "interrupted"


def test_research_api_exposes_unfrozen_comparison_and_stale_trial(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from powercast.api.live import live_router

    search = optuna_fixture(tmp_path)
    search.ask()
    (tmp_path / "development_comparison.json").write_text(
        json.dumps(
            {"status": "development_incomplete", "comparisons": [{"name": "regional_ridge"}]}
        )
    )
    app = FastAPI()
    app.include_router(live_router(tmp_path / "runtime", evidence=tmp_path))
    response = TestClient(app).get("/live/research/search")
    assert response.status_code == 200
    data = response.json()
    assert data["comparisons"] == [{"name": "regional_ridge"}]
    assert data["study_status"]["state"] == "interrupted"
    assert not (tmp_path / "freeze.json").exists()


def test_tuning_refuses_frozen_study(tmp_path):
    (tmp_path / "freeze.json").write_text("{}")
    with pytest.raises(ValueError, match="freeze"):
        study.tune_lightgbm(tmp_path, recover_interrupted=True)
    assert not (tmp_path / "optuna.sqlite3").exists()


def test_tuning_recovers_to_exact_completed_budget_and_checkpoints_sampler(tmp_path, monkeypatch):
    config = study.protocol()
    config["models"]["lightgbm"]["trials"] = 3
    monkeypatch.setattr(study, "protocol", lambda: config)
    monkeypatch.setattr(study, "seal_protocol", lambda output: None)
    monkeypatch.setattr(study, "verify_feature_cache", lambda output: None)
    search = optuna.create_study(
        storage=f"sqlite:///{tmp_path / 'optuna.sqlite3'}", study_name="lightgbm_two_hour_v2"
    )
    first = search.ask()
    search.tell(first, 4.0)
    interrupted = search.ask()
    interrupted.suggest_float("learning_rate", 0.02, 0.1, log=True)
    calls = []

    def evaluate(spec, horizons, **kwargs):
        calls.append(spec["parameters"])
        assert "checkpoint_directory" in kwargs
        assert callable(kwargs["progress"])
        return 3.0

    monkeypatch.setattr(study, "evaluate_spec", evaluate)
    winners = study.tune_lightgbm(tmp_path, recover_interrupted=True)
    assert len(winners) == 3
    assert len(calls) == 2
    assert calls[0]["learning_rate"] == interrupted.params["learning_rate"]
    assert sum(t.state.name == "COMPLETE" for t in search.trials) == 3
    assert sum(t.state.name == "FAIL" for t in search.trials) == 1
    assert (tmp_path / "lightgbm_sampler.joblib").exists()
    assert (tmp_path / "sampler_continuation.json").exists()
    assert study.tune_lightgbm(tmp_path) == winners
    assert len(calls) == 2


def rows_fixture():
    frames = []
    for year in [2021, 2022]:
        for h in [1, 4]:
            for region, load in [("11", 1000.0), ("53", 100.0)]:
                ts = pd.date_range(f"{year}-01-01", periods=24 * 28, freq="h", tz="UTC")
                frames.append(
                    pd.DataFrame(
                        {
                            "region_code": region,
                            "year": year,
                            "horizon_hours": h,
                            "target_ts_utc": ts,
                            "origin_ts_utc": ts - pd.Timedelta(hours=h),
                            "target_load_mw": load,
                            "input_eligible": True,
                            "eligible": True,
                            "prediction_mw": load + np.sin(np.arange(len(ts)) / 20) * 10 + 20,
                        }
                    )
                )
    return pd.concat(frames, ignore_index=True)


def test_partition_metrics_and_bootstrap_match_raw_calculations():
    rows = rows_fixture()
    summary = []
    for (r, y, h), g in rows.groupby(["region_code", "year", "horizon_hours"]):
        summary.append(
            {"region_code": r, "year": y, "horizon_hours": h, **comparison.sufficient_scores(g)}
        )
    grouped = comparison.aggregate_scores(pd.DataFrame(summary), ["region_code", "year"])
    assert grouped.wape_percent.mean() == pytest.approx(primary_score(rows))
    reference = rows.assign(prediction_mw=rows.target_load_mw + 25)
    raw = rows.assign(reference_mw=reference.prediction_mw)
    expected = paired_bootstrap(raw, "prediction_mw", "reference_mw")
    actual = comparison.bootstrap_from_blocks(comparison.paired_blocks(rows, reference))
    assert actual["lower_pp"] == pytest.approx(expected["lower_pp"])
    assert actual["upper_pp"] == pytest.approx(expected["upper_pp"])


def test_missing_prediction_invalidates_score_and_cannot_change_cohort():
    rows = rows_fixture().iloc[:10].copy()
    canonical = rows[study.ROW_COLUMNS].copy()
    rows.loc[0, "prediction_mw"] = np.nan
    reconciled = comparison.reconcile(rows, canonical)
    s = comparison.sufficient_scores(reconciled)
    g = comparison.aggregate_scores(pd.DataFrame([{**s, "name": "candidate"}]), ["name"])
    assert pd.isna(g.wape_percent.iloc[0])
    assert g.forecast_coverage.iloc[0] == 0.9
    with pytest.raises(ValueError, match="cohort"):
        comparison.reconcile(rows.iloc[1:], canonical)
    rows.loc[0, "eligible"] = False
    with pytest.raises(ValueError, match="cohort"):
        comparison.reconcile(rows, canonical)


def test_screening_checkpoints_reuse_completed_fits(tmp_path, monkeypatch):
    rows = rows_fixture()
    folder = tmp_path / "features"
    folder.mkdir()
    for h in [1, 4]:
        rows.loc[rows.horizon_hours.eq(h)].drop(columns="prediction_mw").to_parquet(
            folder / f"h{h:02}.parquet"
        )
    monkeypatch.setattr(
        study, "protocol", lambda: {"development": {"validation_years": [2021, 2022]}}
    )
    monkeypatch.setattr(study, "training_rows", lambda frame, year: frame)
    calls = []
    monkeypatch.setattr(study, "fit_tabular", lambda *args: calls.append(1))
    monkeypatch.setattr(
        study, "predict_tabular", lambda fitted, frame: frame.target_load_mw.to_numpy() + 5
    )
    spec = {"family": "lightgbm", "parameters": {"num_leaves": 15}}
    checkpoint = tmp_path / "screening" / "fixture"
    a = study.evaluate_spec(spec, [1, 4], output=tmp_path, checkpoint_directory=checkpoint)
    assert len(calls) == 4
    b = study.evaluate_spec(spec, [1, 4], output=tmp_path, checkpoint_directory=checkpoint)
    assert a == b and len(calls) == 4
    assert not (tmp_path / "predictions").exists()
    with pytest.raises(ValueError, match="different specification"):
        study.evaluate_spec(
            {"family": "lightgbm", "parameters": {"num_leaves": 31}},
            [1],
            output=tmp_path,
            checkpoint_directory=checkpoint,
        )


def test_comparison_is_development_only_and_reports_missing_candidates(tmp_path, monkeypatch):
    rows = rows_fixture()
    config = {
        "development": {"validation_years": [2021, 2022], "protected_test_year": 2024},
        "target": {"horizons": [1, 4]},
        "regions": ["11", "53"],
        "models": {"classical": {}, "lightgbm": {"trials": 40}},
        "selection": {"tie_tolerance_pp": 0.01},
    }
    monkeypatch.setattr(comparison, "protocol", lambda: config)
    monkeypatch.setattr(comparison, "verify_feature_cache", lambda output: None)
    monkeypatch.setattr(comparison, "render_comparison", lambda *args: None)
    from powercast.v2 import data, evidence

    def forbidden(*args, **kwargs):
        pytest.fail("Development report crossed the protected/freeze boundary")

    monkeypatch.setattr(data, "load_final_hourly", forbidden)
    monkeypatch.setattr(evidence, "freeze_selection", forbidden)
    (tmp_path / "features").mkdir()
    (tmp_path / "features/manifest.json").write_text("{}")
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol": config}))
    directory = tmp_path / "predictions/regional_ridge"
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(
        json.dumps({"specification": {"family": "regional_ridge", "alpha": 100}})
    )
    for h in [1, 4]:
        rows.loc[rows.horizon_hours.eq(h), study.ROW_COLUMNS].to_parquet(
            tmp_path / "features" / f"h{h:02}.parquet"
        )
        for y in [2021, 2022]:
            rows.loc[rows.horizon_hours.eq(h) & rows.year.eq(y)].to_parquet(
                directory / f"{y}_h{h:02}.parquet"
            )
    result = comparison.build_comparison(tmp_path, tmp_path / "reports")
    assert result["status"] == "development_incomplete"
    assert result["provisional_selected"] is None
    assert not (tmp_path / "freeze.json").exists()
    document = json.loads((tmp_path / "development_comparison.json").read_text())
    assert "weekly_naive" in document["failures"]
    assert not document["protected_targets_opened"]
    config["development"]["validation_years"] = [2024]
    (tmp_path / "protocol.json").write_text(json.dumps({"protocol": config}))
    with pytest.raises(ValueError, match="development years"):
        comparison.build_comparison(tmp_path, tmp_path / "reports")


def test_runner_defaults_to_review_without_release_transitions(tmp_path, monkeypatch):
    path = Path("scripts/run_regional_release_v2.py")
    spec = importlib.util.spec_from_file_location("runner_fixture", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "ROOT", tmp_path / "study")
    monkeypatch.setattr(
        sys, "argv", [str(path), "--runtime", str(tmp_path / "runtime"), "--recover-interrupted"]
    )
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(runner.subprocess, "run", run)
    runner.main()
    stages = [c[-1] for c in commands]
    assert "compare" in stages
    assert not {"freeze", "final", "refit", "activate", "bootstrap"}.intersection(stages)
    assert any(c[-2:] == ["lightgbm", "--recover-interrupted"] for c in commands)
    status = json.loads((tmp_path / "study/pipeline_status.json").read_text())
    assert status["state"] == "ready_for_review"


def test_runner_resumes_frozen_evaluation_without_tuning_or_activation(tmp_path, monkeypatch):
    from powercast.v2 import protocol

    path = Path("scripts/run_regional_release_v2.py")
    spec = importlib.util.spec_from_file_location("runner_resume_fixture", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "ROOT", tmp_path / "study")
    verified = []
    monkeypatch.setattr(protocol, "require_freeze", lambda output: verified.append(output))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            "--runtime",
            str(tmp_path / "runtime"),
            "--through",
            "evaluation",
            "--resume-release",
        ],
    )
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(runner.subprocess, "run", run)
    runner.main()
    assert verified == [tmp_path / "study"]
    stages = [c[-1] for c in commands]
    assert "final" in stages
    assert not {
        "prepare",
        "ridge",
        "lightgbm",
        "complete",
        "compare",
        "refit",
        "bootstrap",
        "activate",
        "worker",
    }.intersection(stages)
    status = json.loads((tmp_path / "study/pipeline_status.json").read_text())
    assert status["stage"] == "final_review" and status["state"] == "ready_for_review"
