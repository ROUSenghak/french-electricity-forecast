# Regional experiments: linked map, forecast series and errors

The control tower has two workspaces. **Serving replay** generates and saves a 24-hour
Île-de-France Regional Ridge forecast. **Regional experiments** explores existing
predictions from the six-model development benchmark: 12 regions, the 2023 validation
fold, and horizons +1 through +24 hours. It does not retrain models or issue new forecasts.

## Start and prepare

See [control_tower.md](control_tower_2026_09.md) for the existing serving prerequisites.
Prepare the additional explorer snapshot and launch both services:

```bash
uv sync --locked --extra platform
uv run --extra platform python -m powercast.serving.experiment_data
uv run --extra platform python scripts/run_control_tower.py
```

Open <http://127.0.0.1:8501> and select **Regional experiments**. Restart existing services
to load updated code/artifacts. On this Mac, the verified native interpreter is
`/private/tmp/powercast-classical-native/bin/python`; it can replace `uv run ... python`
when using the already prepared native environment.

Preparation requires these existing, Git-ignored inputs:

- `reports/regional_classical_benchmark/full/experiment_summary.json` and its 24
  `predictions/validation_2023_hNN.parquet` files;
- `data/raw/geography/adminexpress-cog-2024-regions.geojson` and its metadata sidecar.

Geometry preparation uses Shapely and PyProj from the existing GeoPandas dev dependency
tree. These are not required in the serving container. Use the committed lockfile;
preparation was verified with Shapely 2.1.2 and PyProj 3.7.2.

Preparation checks benchmark completion, geometry checksum/CRS, unique region/horizon
keys, complete origin grids, time relationships, finite eligible values, and the protected
consumption cutoff. A temporary directory is published only after preparation completes.
Existing output is never overwritten; use `--output /new/path`, set
`POWERCAST_EXPERIMENTS` to that path, and restart the API for a new snapshot.

The snapshot contains **2,515,968 rows, 8,736 origins and 364 daily partitions** (about
124 MiB here). Origins run from 2023-01-01 00:00 UTC to 2023-12-30 23:00 UTC; the final
target is 2023-12-31 23:00 UTC. Every origin has a 12 × 24 grid, including ineligible rows.
This catalogue is larger than the serving replay's 8,568 origins because the explorer
retains origins with missing historical inputs.

## Architecture and shared controls

```mermaid
flowchart TD
    A[Existing 2023 benchmark predictions] --> C[Validated immutable snapshot]
    B[IGN boundaries and metadata] --> C
    C --> D[Read-only experiment API]
    D --> E[One origin: 12 regions × 24 horizons × 6 models]
    E --> F[Shared region, model and target-hour selection]
    F --> G[France map]
    F --> H[Observation and forecast curves]
    F --> I[Region × horizon errors]
    G -->|Marker click selects region| F
    I -->|Cell centre selects region and hour| F
```

| File | Responsibility |
| --- | --- |
| `src/powercast/serving/experiment_data.py` | Preparation, validation, provenance and bounded reads |
| `src/powercast/api/experiments.py` | `/experiments/catalog` and `/experiments/forecast?origin=...` |
| `src/powercast/dashboard/experiments.py` | Filters, selection state, cards, tables, export and teaching text |
| `src/powercast/dashboard/regional_charts.py` | Map, curves, error grid and comparison scores |
| `tests/dashboard/test_regional_explorer.py` | Numerical, API, chart and Streamlit regression tests |

The API returns 288 rows per origin with all six model columns. Model/region changes
need no new query. Daily partitions are checksum-verified and validated on first access,
with eight cached per store. Streamlit caches successful reads for 60 seconds. Catalogue
and forecast responses carry the snapshot ID; mismatched responses are not displayed.
Files remain immutable while running: publish a new directory and restart instead of
editing a cached partition.

An absent experiment snapshot returns an actionable 503 response without preventing the
separate serving replay from becoming ready. Compose mounts it read-only at
`/app/experiments`; prepare the snapshot before using this optional workspace.

Callbacks update Streamlit state **before** a page rerun. A map marker sets the region;
an error cell sets region and target hour. Sidebar, cards, map outline, series target line,
error-grid outline and export use that shared state. A region dropdown and keyboard-
operable slider provide alternatives to chart clicking.
On touch screens, the first tap shows a tooltip; tap again to select the marker or cell.

## Read the visuals correctly

- **Map:** forecast demand, observed demand, or forecast minus observation, in MW.
  INSEE region codes join forecasts to IGN boundaries. Colours use limits over the full
  24-hour origin for the selected model/metric, so the slider cannot recolour an identical
  value. Signed errors have symmetric limits. Hover shows region names and values.
- **Series:** actual demand, selected model and optional comparisons. The vertical line
  marks the selected target hour. Missing values remain gaps.
- **Error grid:** one signed error per region/horizon for this origin and model. Blue
  means underprediction; orange means overprediction. Hover gives full region names;
  compact region codes keep the grid readable on mobile. This is not average error by
  horizon across the full benchmark.
- **Grey:** unavailable, never zero. Corse has geometry but no benchmark observations;
  overseas regions are outside the map. No synthetic forecasts fill these areas.

The map uses Lambert-93, simplified at 500 metres and rendered locally with Plotly
polygons. Pieces below 0.25 km² and interior rings are omitted from this display geometry;
it is not suitable for measuring area. No external map tiles, tokens or CDN geography
downloads are required. The 2024 boundary edition introduces no 2024 consumption data.

All forecast curves and model scores use the original `common_eligible` mask: identical
usable rows for every model. Available observations remain visible when a forecast
comparison is ineligible. Some origins after the October data gap have no comparable
forecasts; the page explains that state and keeps available observations visible.

## Models and evaluation metrics

The models are weekly naïve, pooled Ridge with demand/calendar, pooled Ridge with
demand/calendar/lagged weather, regional Ridge with demand/calendar, ARIMA(2,1,0), and
SARIMA(1,0,0) × (1,0,0,24). The weather model is the original pooled challenger, not the
later separate regional weather experiment. Subsequent hybrid experiments are outside
this snapshot. No challenger is promoted into serving by this frontend change.

For matched eligible hours, let `e = forecast − actual`:

| Metric | Calculation | Interpretation |
| --- | --- | --- |
| MAE (MW) | mean(abs(e)) | Typical absolute miss |
| RMSE (MW) | sqrt(mean(e²)) | Gives large misses more weight |
| WAPE (%) | 100 × sum(abs(e)) / sum(abs(actual)) | Error relative to total observed demand |
| Bias (MW) | mean(e) | Positive = overprediction; negative = underprediction |

The table compares six models for **one region and origin**, on identical eligible hours.
Zero eligible hours or a zero WAPE denominator produces an unavailable score. A small
bias can conceal cancelling errors. A good day is insufficient evidence for model
selection: review the multi-year benchmark before promotion.

The CSV contains 24 rows for the selected region, timestamps, eligibility, all six model
forecasts, and selected-model prediction/error columns. It follows region, origin and model
selection. The slider highlights a target in the charts but does not truncate the export.

## Verify and learn

```bash
uv run --extra platform pytest -p no:cacheprovider
uv run --extra platform ruff check --no-cache src/powercast/api src/powercast/dashboard \
  src/powercast/serving/experiment_data.py tests/api tests/dashboard
uv run --extra platform ruff format --no-cache --check src/powercast/api \
  src/powercast/dashboard src/powercast/serving/experiment_data.py tests/api tests/dashboard
```

Tests independently calculate metrics, reject invalid/corrupt evidence, preserve missing
values, exercise entirely unavailable origins, and check shared selections and reruns.
Real-artifact tests reconcile the prepared snapshot with all 24 source partitions at
three origins, including March/October DST transitions. Those checks skip explicitly on
checkouts without the data; synthetic checks still run.

Browser QA covers linked map/error-cell selection, the slider, model/origin controls,
CSV download, and desktop/mobile layouts. Local screenshots and records live in
`reports/control_tower/regional_explorer_review/`. Existing repository-wide lint failures
in older notebooks and a temporary PDF script remain separate. Docker execution is
unverified because Docker is not installed on this Mac.

Verified on 6 September 2026: **110 tests passed** (397 dependency deprecation warnings).
Ruff lint and formatting pass for all 64 Python files under `src/`, `tests/` and `scripts/`;
the lockfile check, wheel/source distribution build and Git whitespace check pass.
Desktop (1440 × 1080) and mobile (390 × 844) browser checks passed, including exact
region/hour selection, model/origin changes, CSV reconciliation, the real October empty
state, and returning to the serving replay. Mobile has no horizontal page overflow.
The existing serving example still reproduces within 5 × 10⁻¹¹ MW, and repeat requests
return identical saved results. Repository-wide checks still report the pre-existing
344 lint findings and four formatting failures outside the verified Python directories.

**Exercise:** select 10 January 2023, SARIMA, and Regional Ridge as a comparison. Click
Bretagne's `53` marker and move from +1h to +24h. Click an orange error cell: identify its
region/hour and explain what overprediction means. Can this chart alone establish its
cause? Download the CSV and calculate MAE using eligible rows. Finally, select 30 October
and explain why unavailable comparisons are more honest than a made-up zero-error forecast.
