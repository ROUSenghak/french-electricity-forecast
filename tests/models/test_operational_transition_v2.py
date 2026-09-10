"""Operational preparation, current reports and honest pilot denominators."""

import pandas as pd

from powercast.v2 import backfill
from powercast.v2.pilot import pilot_evidence
from powercast.v2.reporting import refresh_reports
from powercast.v2.runtime import LiveStore


def test_source_recovery_requires_matching_explicit_success():
    from powercast.v2.status_view import source_attempt_summary

    jobs = [
        {"status": "ingest_failed", "recorded": "2026-09-10T06:50Z"},
        {"status": "weather_date_failed", "recorded": "2026-09-10T06:51Z"},
        {"status": "ingested", "recorded": "2026-09-10T07:50Z"},
    ]
    result = {row["Stage"]: row for row in source_attempt_summary(jobs)}
    assert result["Demand ingestion"]["Recovery evidence"] == "2026-09-10T07:50Z"
    assert result["Weather archive"]["Recovery evidence"] == "Not recorded in this window"


def test_operational_hourly_uses_utc_grid_and_preserves_missing_inputs(tmp_path, monkeypatch):
    from powercast.v2 import cli, data, sources

    history = pd.DataFrame(
        {
            "region_code": ["11"],
            "target_ts_utc": pd.to_datetime(["2024-12-31T23:00Z"]),
            "target_load_mw": [100.0],
        }
    )
    (tmp_path / "decision.json").write_text("{}")
    monkeypatch.setattr(cli, "require_freeze", lambda output: {})
    monkeypatch.setattr(cli, "final_directory", lambda output: tmp_path)
    monkeypatch.setattr(cli, "protocol", lambda: {"regions": ["11"]})
    monkeypatch.setattr(cli, "stamp", lambda: "2025-01-01T03:30:00+00:00")
    monkeypatch.setattr(data, "prepare_development", lambda output: history.iloc[:0])
    monkeypatch.setattr(data, "load_final_hourly", lambda output: (history, {}))
    monkeypatch.setattr(data, "attach_calendar", lambda frame, calendar: frame)
    monkeypatch.setattr(sources, "calendar_asof", lambda root, now: None)
    store = LiveStore(tmp_path / "live.sqlite3")
    observed = history.assign(
        target_ts_utc=pd.Timestamp("2025-01-01T00:00Z"),
        target_quality_status="complete",
        source_cadence_minutes=30,
    )
    store.ingest(
        observed, retrieved_at="2025-01-01T02:00Z", source_id="test", source_kind="consolidated"
    )

    result = cli.operational_hourly(tmp_path, tmp_path)

    assert str(result.target_ts_utc.dt.tz) == "UTC"
    assert result.target_ts_utc.max() == pd.Timestamp("2025-01-02T04:00Z")
    assert not result.duplicated(["region_code", "target_ts_utc"]).any()
    assert result.target_load_mw.notna().sum() == 2
    assert result.target_load_mw.isna().sum() == 28


def test_backfill_resumes_completed_months_and_preserves_gaps(tmp_path, monkeypatch):
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs)
        if kwargs.get("start") == pd.Timestamp("2025-02-01", tz="UTC"):
            raise ValueError("Source returned no records")
        return None, {"complete_hours": 10, "expected_hours": 10}

    monkeypatch.setattr(backfill, "fetch_demand", fetch)
    result = backfill.backfill_history(tmp_path, end="2025-03-01T00:00Z")
    assert not result["all_historical_grids_complete"]
    assert [p["state"] for p in result["periods"]] == ["archived", "unavailable"]
    assert len(calls) == 3
    backfill.backfill_history(tmp_path, end="2025-03-01T00:00Z")
    assert len(calls) == 5  # Retry the unavailable month and refresh live continuation only.


def test_pilot_elapsed_week_without_job_evidence_is_not_complete(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    store.state("pilot_started", "2026-09-01T00:00:00+00:00")
    result = pilot_evidence(tmp_path, pd.Timestamp("2026-09-08T01:00Z"))
    assert result["jobs_due_so_far"] == 2016
    assert result["unaccounted_jobs"] == 2016
    assert not result["seven_day_collection_complete"]
    store.attempt("2026-09-01T00:00:00+00:00", "11", "missed", "Host asleep")
    result = pilot_evidence(tmp_path, pd.Timestamp("2026-09-01T01:01Z"))
    assert result["jobs_due_so_far"] == 24
    assert result["accounted_jobs"] == 1
    assert result["availability_due_so_far"] == 0


def test_reports_replace_stale_next_step_and_mark_snapshot_age(tmp_path):
    output, reports = tmp_path / "evidence", tmp_path / "reports"
    output.mkdir()
    reports.mkdir()
    legacy = (
        "<html><body>Next: complete development, review this evidence, "
        "freeze the method, then evaluate 2024 once.</body></html>"
    )
    (reports / "annual_demand.html").write_text(legacy)
    value = refresh_reports(output, reports, tmp_path / "runtime", decorate=True)
    assert value["final_evaluation"] is None
    assert "No final score is available" in (reports / "final_evaluation.html").read_text()
    assert "powercast-current-status" in (reports / "annual_demand.html").read_text()
    assert "Next: complete development" not in (reports / "annual_demand.html").read_text()
    assert "snapshot is stale" in (reports / "current_status.html").read_text()
    assert (reports / "archive/before_source_amendment/annual_demand.html").read_text() == legacy
    refresh_reports(output, reports, tmp_path / "runtime", decorate=True)
    assert (reports / "annual_demand.html").read_text().count('id="powercast-current-status"') == 1


def test_observation_source_status_survives_storage_and_restore(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    frame = pd.DataFrame(
        {
            "region_code": ["11"],
            "target_ts_utc": pd.to_datetime(["2026-09-01T00:00Z"]),
            "target_load_mw": [100.0],
            "source_cadence_minutes": [30],
            "target_quality_status": ["complete"],
            "source_status": ["consolidated"],
        }
    )
    store.ingest(
        frame, retrieved_at="2026-09-01T02:00Z", source_id="one", source_kind="consolidated"
    )
    found = store.observations("2026-09-01T00:00Z", "2026-09-01T00:00Z", asof="2026-09-01T03:00Z")
    assert found.source_status.tolist() == ["consolidated"]
    backup = store.backup(tmp_path / "backup.sqlite3")
    restored = LiveStore.restore(backup, tmp_path / "restored.sqlite3")
    with restored.connect() as db:
        assert db.execute("SELECT source_status FROM observations").fetchone()[0] == "consolidated"


def test_challenger_failure_does_not_skip_calendar_refresh(tmp_path, monkeypatch):
    from powercast.v2 import worker as module

    issue = pd.Timestamp("2026-09-01T00:50Z")
    monkeypatch.setattr(module, "stamp", lambda: issue.isoformat())
    monkeypatch.setattr(module, "fetch_demand", lambda **kwargs: (None, {}))
    calendar_calls = []
    monkeypatch.setattr(module, "prepare_calendar", lambda root: calendar_calls.append(root))

    def weather(root):
        raise ValueError("Challenger unavailable")

    monkeypatch.setattr(module, "archive_weather", weather)
    worker = module.Worker(tmp_path)
    worker.ingest()
    assert calendar_calls == [tmp_path]
    with worker.store.connect() as db:
        assert (
            db.execute("SELECT COUNT(*) FROM jobs WHERE status='weather_date_failed'").fetchone()[0]
            == 1
        )
    worker.ingest()
    assert calendar_calls == [tmp_path]


def test_pilot_counts_equivalent_utc_job_strings(tmp_path):
    store = LiveStore(tmp_path / "live.sqlite3")
    store.state("pilot_started", "2026-09-01T00:00:00+00:00")
    # Worker.attempt serializes a Timestamp with a space, unlike saved payload ISO strings.
    store.attempt(pd.Timestamp("2026-09-01T00:00Z"), "11", "missed", "Host unavailable")
    result = pilot_evidence(tmp_path, pd.Timestamp("2026-09-01T00:01:01Z"))
    assert result["jobs_due_so_far"] == 12
    assert result["accounted_jobs"] == 1
    assert result["successful_jobs"] == 0
    assert result["unaccounted_jobs"] == 11


def test_status_report_uses_current_worker_evidence_and_collapses_audit(tmp_path):
    store = LiveStore(tmp_path / "runtime/live.sqlite3")
    store.state("heartbeat", "2000-01-01T00:00:00+00:00")
    reports = tmp_path / "reports"
    value = refresh_reports(tmp_path / "evidence", reports, tmp_path / "runtime")
    assert not value["operations"]["worker_alive"]
    page = (reports / "index.html").read_text()
    assert "Open the visual control tower" in page
    assert "Technical evidence and source audit</summary>" in page
    assert "Worker heartbeat stale or absent" in page or "Heartbeat stale or absent" in page
