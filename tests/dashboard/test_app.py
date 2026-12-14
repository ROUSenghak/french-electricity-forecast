"""Real Streamlit reruns of every page, with a local API client as the transport."""

from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from powercast.api.app import Settings, create_app
from powercast.dashboard import france_map as fmap
from powercast.serving.experiment_data import REGIONS
from powercast.v2.runtime import LiveStore

SAMPLE = Path("data/sample/retrospective_forecasts.parquet")
RECORD = Path("docs/chronos2_evidence.json")


def page(name):
    from powercast.dashboard import app

    getattr(app, name)()


def run(name):
    return AppTest.from_function(page, args=(name,), default_timeout=60).run()


def connect(monkeypatch, tmp_path, *, benchmark, live=None):
    settings = Settings(
        bundle=tmp_path / "absent_bundle",
        replay=tmp_path / "absent_replay",
        run_db=tmp_path / "runs.sqlite3",
        live_runtime=live or tmp_path / "live",
        release_evidence=tmp_path / "evidence",
        experiments=tmp_path / "experiments",
        benchmark=benchmark,
        benchmark_record=RECORD,
    )
    client = TestClient(create_app(settings))

    def transport(method, url, **kwargs):
        kwargs.pop("timeout", None)
        return client.request(method, url.removeprefix("http://127.0.0.1:8000"), **kwargs)

    monkeypatch.setattr(httpx, "request", transport)
    return client


def saved_forecast(root, origin, region="11", history_hours=50, past_load=4900.0):
    store = LiveStore(root / "live.sqlite3")
    targets = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="h")
    predictions = [
        {
            "region_code": region,
            "origin_ts_utc": origin.isoformat(),
            "target_ts_utc": t.isoformat(),
            "horizon_hours": h,
            "input_eligible": True,
            "prediction_mw": 5000.0 + 10 * h,
            "lower_mw": 4800.0 + 10 * h,
            "upper_mw": 5200.0 + 10 * h,
            "calibration_count": 400,
        }
        for h, t in enumerate(targets, start=1)
    ]
    history = [
        {"target_ts_utc": t.isoformat(), "target_load_mw": past_load}
        for t in pd.date_range(
            origin - pd.Timedelta(hours=history_hours), origin - pd.Timedelta(hours=2), freq="h"
        )
    ]
    store.save(
        {
            "run_id": f"run-{region}-{origin:%Y%m%d%H}",
            "origin_ts_utc": origin.isoformat(),
            "issued_at": origin.isoformat(),
            "region_code": region,
            "release_id": "f" * 64,
            "mode": "validated_shadow",
            "input_id": "x",
            "latest_load_hour_utc": (origin - pd.Timedelta(hours=2)).isoformat(),
            "latest_retrieval": origin.isoformat(),
            "predictions": predictions,
            "history": history,
        }
    )
    return store


def test_every_page_works_on_a_fresh_checkout(tmp_path, monkeypatch):
    """No runtime, no worker, no generated artifacts: pages explain instead of failing."""
    with connect(monkeypatch, tmp_path, benchmark=[tmp_path / "absent.parquet"]):
        forecast = run("forecast_page")
        assert not forecast.exception
        assert "No forecasts are stored" in forecast.info[0].value
        history = run("historical_page")
        assert not history.exception
        assert "not available" in history.info[0].value
        comparison = run("comparison_page")
        assert not comparison.exception
        table = comparison.dataframe[0].value
        # Committed evidence record; the 2024 decision needs the local release package.
        assert table.loc[table.Method.eq("Chronos-2"), "Sep–Dec 2026"].item() == "3.69 %"
        assert table.loc[table.Method.eq("LightGBM"), "2024 test"].item() == "—"
        status = run("status_page")
        assert not status.exception
        assert "No live database" in status.warning[0].value
        assert not run("about_page").exception


def test_demo_mode_uses_bundled_sample(tmp_path, monkeypatch):
    with connect(monkeypatch, tmp_path, benchmark=[tmp_path / "absent.parquet", SAMPLE]):
        history = run("historical_page")
        assert not history.exception
        assert "bundled sample" in history.caption[1].value
        assert history.select_slider[0].options == ["1 hour ahead", "24 hours ahead"]
        assert len(history.get("plotly_chart")) == 1
        history.toggle[0].set_value(True).run()
        assert not history.exception
        assert "Chronos-2 (research benchmark)" in set(history.dataframe[0].value.Method)


def test_forecast_page_falls_back_to_latest_saved_forecast(tmp_path, monkeypatch):
    origin = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(days=3)
    saved_forecast(tmp_path / "live", origin)
    with connect(monkeypatch, tmp_path, benchmark=[SAMPLE], live=tmp_path / "live"):
        forecast = run("forecast_page")
        assert not forecast.exception
        assert "Not current" in forecast.markdown[0].value
        assert "live worker is not running" in forecast.warning[0].value
        assert "peak at **5,240 MW**" in forecast.markdown[1].value
        # Only Île-de-France was forecast: the map greys the rest and the total is withheld.
        assert forecast.metric[0].value == "—"
        assert forecast.metric[2].value == "1 of 12"
        ranked = forecast.dataframe[0].value
        assert ranked.Region[0] == "Île-de-France" and ranked["Forecast (MW)"].isna().sum() == 11
        figure = forecast.get("plotly_chart")[1].proto.spec
        assert "90 % range" in figure
        forecast.selectbox(key="region").set_value("24").run()
        assert not forecast.exception
        assert "No forecast was produced for Centre-Val de Loire" in forecast.warning[-1].value


def test_forecast_page_marks_current_forecast_live(tmp_path, monkeypatch):
    store = saved_forecast(tmp_path / "live", pd.Timestamp.now(tz="UTC").floor("h"))
    store.state("heartbeat", pd.Timestamp.now(tz="UTC").isoformat())
    with connect(monkeypatch, tmp_path, benchmark=[SAMPLE], live=tmp_path / "live"):
        forecast = run("forecast_page")
        assert not forecast.exception
        assert forecast.markdown[0].value.startswith(":green-badge[Live]")
        assert not forecast.warning


def test_france_overview_shows_every_region(tmp_path, monkeypatch):
    origin = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1)
    for code in REGIONS:
        # Nine days of saved history, as the worker stores, so last week is known.
        saved_forecast(tmp_path / "live", origin, code, history_hours=216, past_load=4000.0)
    with connect(monkeypatch, tmp_path, benchmark=[SAMPLE], live=tmp_path / "live"):
        forecast = run("forecast_page")
        assert not forecast.exception
        assert forecast.subheader[0].value == "All regions"
        assert forecast.metric[0].value == f"{12 * 5010:,} MW"
        assert forecast.metric[1].value == f"{12 * 5240:,} MW"
        assert forecast.metric[2].value == "12 of 12"
        ranked = forecast.dataframe[0].value
        assert len(ranked) == 12
        assert ranked["vs last week (%)"].tolist() == pytest.approx([25.2] * 12, abs=0.06)
        spec = forecast.get("plotly_chart")[0].proto.spec
        assert "+25.2 %" in spec and "Same hour last week: 4,000 MW" in spec
        forecast.select_slider(key="map_hour").set_value(24).run()
        forecast.radio(key="map_metric").set_value(fmap.DEMAND).run()
        assert not forecast.exception
        assert forecast.metric[0].value == f"{12 * 5240:,} MW"
        assert "5.2 GW" in forecast.get("plotly_chart")[0].proto.spec


def test_map_overview_and_clicks():
    origin = pd.Timestamp("2026-12-01T12:00Z")
    rows = pd.DataFrame(
        {
            "region_code": ["11", "53"],
            "target_ts_utc": [(origin + pd.Timedelta(hours=1)).isoformat()] * 2,
            "horizon_hours": [1, 1],
            "prediction_mw": [11000.0, 3000.0],
            "lower_mw": [None, None],
            "upper_mw": [None, None],
        }
    )
    week_ago = (origin + pd.Timedelta(hours=1) - pd.Timedelta(days=7)).isoformat()
    runs = [
        {"region_code": "11", "history": [{"target_ts_utc": week_ago, "target_load_mw": 10000.0}]},
        {"region_code": "53", "history": []},  # gap in the source: no comparison, not zero
    ]
    frame = fmap.overview(rows, runs)
    assert frame.change_pct.iloc[0] == pytest.approx(10.0)
    assert pd.isna(frame.change_pct.iloc[1])
    # The colour scale spans at least ±5 % and is symmetric around "no change".
    assert fmap.limits(frame, fmap.CHANGE) == pytest.approx((-10.0, 10.0))
    figure = fmap.france_map(frame, 1, "53", fmap.CHANGE)
    # 13 regions drawn (12 + Corse), then labels, the Corse note and the colour bar.
    assert len(figure.data) == 16
    assert fmap.clicked_region({"points": [{"customdata": ["53", "Bretagne"]}]}) == "53"
    assert fmap.clicked_region({"points": []}) is None
    assert fmap.clicked_region(None) is None


def test_connection_error(monkeypatch):
    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(httpx, "request", unavailable)
    app = run("forecast_page")
    assert not app.exception
    assert "Cannot reach" in app.error[0].value


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample not present")
def test_sample_is_the_full_benchmark_unchanged():
    full = Path("artifacts/chronos2/predictions.parquet")
    if not full.exists():
        pytest.skip("Full benchmark output is not present")
    sample = pd.read_parquet(SAMPLE)
    expected = pd.read_parquet(full, columns=list(sample.columns))
    expected = expected.loc[expected.horizon_hours.isin([1, 24])].reset_index(drop=True)
    pd.testing.assert_frame_equal(sample, expected)
