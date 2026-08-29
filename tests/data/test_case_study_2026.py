import pandas as pd

from powercast.data.case_study_2026 import aggregate_realtime_load


def test_realtime_load_uses_benchmark_half_hour_semantics() -> None:
    source = pd.DataFrame(
        {
            "ts_utc": pd.date_range("2026-06-01T08:00:00Z", periods=4, freq="15min"),
            "load_mw": [58_000.0, 59_000.0, 60_000.0, 61_000.0],
        }
    )

    hourly = aggregate_realtime_load(source)

    assert hourly.loc[0, "load_mw"] == 59_000.0
    assert hourly.loc[0, "observation_count"] == 2


def test_realtime_load_preserves_incomplete_hour_as_missing() -> None:
    source = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2026-06-01T08:00:00Z", "2026-06-01T08:15:00Z"]),
            "load_mw": [58_000.0, 59_000.0],
        }
    )

    hourly = aggregate_realtime_load(source)

    assert pd.isna(hourly.loc[0, "load_mw"])
    assert hourly.loc[0, "observation_count"] == 1
