# Sample data

`retrospective_forecasts.parquet` lets the application's Historical analysis and Model
comparison pages work on a fresh checkout, without the local runtime or a running worker.

It contains the 1-hour-ahead and 24-hour-ahead rows of `artifacts/chronos2/predictions.parquet`
(SHA-256 `4e3ccf9445b30196f614f4c5920e585b583cd8d0ff0871ba43a09eaa572cae6c`, recorded in
[`docs/chronos2_evidence.json`](../../docs/chronos2_evidence.json)), copied without changes:

- 12 regions, hourly origins 2026-09-11 00:00 to 2026-12-10 23:00 UTC, 52,416 rows;
- RTE actual demand (`target_load_mw`, real-time values from September onward);
- retrospective forecasts from the active LightGBM release, Chronos-2 and the weekly naive
  baseline, with 90 % intervals for the first two.

These are retrospective forecasts: the models were run after the fact on past origins, using
only data available two hours before each origin. They are not forecasts that were issued live.
RTE éCO2mix data is published under the Etalab Open Licence 2.0.

The API uses the full benchmark file when it exists and falls back to this sample otherwise.
