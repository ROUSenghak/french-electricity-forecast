"""Actual Streamlit reruns with isolated live state and unavailable archives."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from powercast.api.app import Settings, create_app


@pytest.fixture
def app_client(tmp_path, monkeypatch):
    settings = Settings(
        bundle=tmp_path / "absent_bundle",
        replay=tmp_path / "absent_replay",
        run_db=tmp_path / "runs.sqlite3",
        live_runtime=tmp_path / "live",
        release_evidence=tmp_path / "evidence",
        experiments=tmp_path / "experiments",
    )
    with TestClient(create_app(settings)) as client:

        def transport(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", transport)
        yield client


def test_default_is_live_without_silent_ridge_fallback(app_client):
    assert app_client.get("/health/application").status_code == 200
    assert app_client.get("/health/ready").status_code == 503
    app = AppTest.from_file(
        Path("src/powercast/dashboard/app.py").resolve(), default_timeout=30
    ).run()
    assert not app.exception
    assert app.session_state["navigation"] == "live"
    assert any("No verified live model" in w.value for w in app.warning)
    assert "run" not in app.session_state
    assert app.query_params["page"] == ["live"]
    next(w for w in app.radio if w.label == "Workspace").set_value("health").run()
    assert not app.exception
    assert any("System health" in s.value for s in app.subheader)


def test_direct_link_to_replay_and_missing_archive(app_client):
    app = AppTest.from_file(Path("src/powercast/dashboard/app.py").resolve(), default_timeout=30)
    app.query_params["page"] = "replay"
    app.run()
    assert not app.exception
    assert app.session_state["navigation"] == "replay"
    assert any("not available" in x.value for x in app.info)
    next(w for w in app.radio if w.label == "Workspace").set_value("archive").run()
    assert not app.exception
    assert any("Legacy Ridge replay artifacts" in x.value for x in app.warning)
