"""Exercise real Streamlit reruns with a local API test client as the transport."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("fastapi")
import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from powercast.api.app import Settings, create_app


def test_real_replay_dashboard(tmp_path, monkeypatch):
    if not Path("artifacts/control_tower/replay/manifest.json").exists():
        pytest.skip("Prepare the real replay snapshot for dashboard integration checks")
    settings = Settings(run_db=tmp_path / "runs.sqlite3")
    with TestClient(create_app(settings)) as client:

        def transport(method, url, **kwargs):
            kwargs.pop("timeout", None)
            return client.request(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", transport)
        app = AppTest.from_file(
            Path("src/powercast/dashboard/app.py").resolve(), default_timeout=30
        )
        app.query_params["page"] = "archive"
        app.run()
        assert not app.exception
        assert len(app.get("plotly_chart")) == 2
        assert len(app.dataframe) >= 2
        run = app.session_state["run"]
        expected = pd.read_csv(settings.bundle / "example_expected.csv")
        np.testing.assert_allclose(
            [row["prediction_mw"] for row in run["predictions"]],
            expected.prediction_mw,
            rtol=1e-12,
        )
        app.toggle[0].set_value(False).run()
        assert not app.exception
        assert len(app.get("plotly_chart")) == 1
        assert "target_load_mw" not in app.dataframe[0].value.columns
        next(w for w in app.selectbox if w.label == "Forecast hour (UTC)").set_value(
            "2023-01-10T01:00:00+00:00"
        ).run()
        # A changed selection cannot silently change the displayed forecast.
        assert app.session_state["run"]["run_id"] == run["run_id"]
        next(w for w in app.button if w.label == "Generate forecast").click().run()
        assert not app.exception
        assert app.session_state["run"]["run_id"] != run["run_id"]


def test_dashboard_connection_error(monkeypatch):
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "request", unavailable)
    app = AppTest.from_file(Path("src/powercast/dashboard/app.py").resolve()).run()
    assert not app.exception
    assert "Cannot reach" in app.error[0].value
