# Regional release v2: implementation and learning record

This release implements the agreed 12-region scientific pipeline and local live pilot.
The protocol is `configs/regional_release_v2.yaml`; it uses a two-hour load allowance.
Existing one-hour research artifacts and replay bundles remain unchanged.

## Implementation status

- Protocol: declared before new experiments.
- Data, features, metrics and initial leakage checks: implemented and tested.
- Development study: 40 completed trials and all 216 finalist fits; comparison ready for review.
- Freeze, final evaluation and operational refit: see the
  [final-stage runbook](final_evaluation_and_pilot.md) and durable pipeline status for execution.
- The original September 9 preflight failure is preserved. The linked
  [source-quality amendment](source_quality_amendment.md) allows the documented boundary records.
  See the [current evidence index](../reports/regional_release_v2/index.html) for execution status.
- Live worker, API and dashboard: implemented. Actual pilot activation and collection are
  reported from the registry and scheduled-job records, not assumed from implementation.
- Seven-day observation: incomplete; no seasonal reliability claim.

Seven-day evidence requires actual elapsed operation. Synthetic tests or historical
replay do not satisfy that requirement. Final evaluation failures will be reported;
2024 will never be reused for tuning within this release.

The durable execution status is `artifacts/regional_release_v2/pipeline_status.json`.
The model card and release decision are generated only after final evaluation, under
`reports/regional_release_v2`. Descriptive development plots are already available in
`reports/regional_release_v2/development_exploration.html`.
Verification logs and the timestamped check record are under
`reports/regional_release_v2/verification`. The record distinguishes completed local checks
from the running study, pending final evaluation and unexecuted container checks.

## Architecture and source boundaries

`src/powercast/v2` adds a separate protocol, feature builder, model adapters, study,
evaluation, registry, observation store and worker. It reuses the existing calendar,
data lineage and chart implementations. The original national specification and the
one-hour regional notebooks remain historical research, not this release's serving contract.

```mermaid
flowchart LR
  D[Immutable development sources 2017–2023] --> F[Two-hour features]
  F --> T[Expanding validation 2021–2023]
  T --> S[Bounded tuning and paired comparisons]
  S --> Z[Freeze method and code hashes]
  Z --> E[Protected 2024 evaluation once]
  E --> R[Separate operational refit and package]
  R --> A[Atomic shadow activation]
  O[Hourly source snapshots] --> W[Scheduled worker]
  A --> W
  W --> I[Immutable issued forecasts]
  O --> V[Observation vintages]
  I --> M[Revision-aware evaluation and monitoring]
  V --> M
  M --> U[Live API and linked dashboard]
```

Development artifacts live in `artifacts/regional_release_v2`; the protected raw copy is
created in `protected_2024` only after the freeze. Operational raw downloads, SQLite,
calendar vintages, issued weather archives and registry live outside the synced repository:
`~/Library/Application Support/Powercast/runtime` on macOS, or
`~/.local/share/powercast/runtime` on Linux. Override with `POWERCAST_LIVE_RUNTIME`.
The isolated 2026 case study is not modified or used for selection.

The [official RTE regional live feed](https://odre.opendatasoft.com/explore/dataset/eco2mix-regional-tr/api/)
publishes quarter-hour observations and refreshes hourly. V2 requires four complete slots;
consolidated half-hour partitions require two. Mixed, duplicated, partial or inconsistent
hours remain missing. Source cadence is explicit, not inferred from an incomplete hour.
Known nonexistent 02:xx spring-clock labels are quarantined consistently with the established
historical loader; an hour is retained only when its correctly labelled slots are all present.
Null future placeholders never establish freshness. Raw bodies and retrieval metadata are immutable.
An independent reaggregation of every 2017–2023 partition found exact demand parity with the
existing development loader, including missing values. Each year quarantines 24 known bad spring
labels across the 12 regions and retains 12 missing autumn hours. The reconciliation is saved in
`reports/regional_release_v2/historical_aggregation_reconciliation.json`.

The September 6 operational bootstrap found consolidated observations only through June 2026,
and obtained the separate live archive from August onward. July remains an explicit gap.
Historical and operational measurements are not assumed identical; `reconcile` reports overlap
and revision differences, or explicitly reports that no overlap exists.

The [Open-Meteo Single Runs endpoint](https://open-meteo.com/en/docs/single-runs-api) is archived
daily as a separate weather challenger source. It preserves an explicitly requested UTC model
initialization and our retrieval timestamp; initialization is not public availability time.
The first ordinary forecast download is also retained and explicitly lacks a run timestamp.
This growing archive is not presented as a complete historical forecast-vintage dataset or
included in the active demand model.

## Scientific interpretation

The 15 numeric covariates are eight calendar features and seven demand features, plus a
separate region identity. The latter is categorical in pooled LightGBM. Demand features are:
latest available demand, origin lags 24/168 hours, target lag 168 hours, 24/168-hour rolling
means ending at origin minus two hours, and latest-minus-24-hour demand change.

Calendar features are cyclic target hour and day-of-year pairs, weekend, daylight saving,
public holiday and the applicable school-holiday zone. Calendar joins use Paris civil dates;
the target grid and forecast identities remain UTC, including daylight-saving transitions.

Ridge alpha screening uses the existing 16-value grid on horizons 1, 4, 12 and 24 and all three
validation years. The chosen pooled and regional Ridge settings are then evaluated on all 24
horizons. LightGBM uses 40 seeded trials on the same screening horizons, then three full-horizon
finalists. It trains absolute error with inverse training-region demand-total weights. There
are at most two concurrent fits. Five bounded ARIMA/SARIMA specifications and weekly naïve
complete the comparison. Classical forecasts project the state at origin minus two hours by
3 through 26 steps, corresponding to forecast horizons 1 through 24.

For each region/year, WAPE is `100 × sum(abs(prediction − actual)) / sum(abs(actual))`.
The primary score averages the 36 development region/year scores equally. Aggregate WAPE,
MAE, RMSE, signed bias, peak errors and coverage provide complementary evidence. Repeated
predictions of the same target hour are forecast instances; they are not additional energy.

Eligibility is defined from inputs and observations before scoring predictions. Forecast
coverage uses eligible inputs, including targets whose actuals have not yet arrived. Missing
forecasts cannot disappear from the cohort or obtain a better primary score. Boundaries are
purged by 24 hours, and fitted training labels must be available by their recorded cutoff.

Intervals use the prior 90 days of out-of-sample absolute errors separately by region/horizon,
with at least 200 eligible residuals and the higher empirical 90th percentile. Calibration is
updated only once the actual is available. Revisions retain separate scores; the live residual
stream uses the first complete observed vintage. Nominal 90% is an empirical target, not a
distribution-free guarantee under time-series dependence.

Before freezing, the declared protocol and all 24 feature-cache checksums are verified against
their recorded code and development inputs. Protected evaluation access rechecks the frozen
code, dependencies, development data and forecast evidence; changed artifacts block access.

Final gates require complete forecasts, no region more than 5% relatively worse than regional
Ridge, favourable paired 95% bootstrap evidence for a complex replacement, and overall/regional
interval coverage within 85–95%. The bootstrap resamples paired seven-day blocks while keeping
regions and horizons together. Failures produce `experimental_shadow`, never silent retuning.

## Reproducible runbook

Install the locked platform and training extras with Python 3.12. On Apple Silicon use a native
arm64 Python and native Homebrew `libomp`; on Linux the LightGBM runtime requires `libgomp1`.
This session also prepares a persistent interpreter at
`~/Library/Application Support/Powercast/venv/bin/python`. Commands below use `python` to mean
that configured interpreter, from the repository root.

```bash
python -m powercast.v2.cli protocol
python -m powercast.v2.cli prepare
python -m powercast.v2.cli ridge
python -m powercast.v2.cli lightgbm
python -m powercast.v2.cli classical
python -m powercast.v2.cli complete
python -m powercast.v2.cli weather
python -m powercast.v2.cli diagnostics
python -m pytest -p no:cacheprovider -q
python -m powercast.v2.cli freeze
python -m powercast.v2.cli final
python -c 'from powercast.v2.report import model_card; model_card()'
python -m powercast.v2.cli bootstrap
python -m powercast.v2.cli refit
python -m powercast.v2.cli activate RELEASE_ID
python scripts/run_control_tower.py --live-worker
```

`scripts/run_regional_release_v2.py` resumes development, writes status and stage logs, and
stops at a comparison report by default. See [recovery and selection](development_model_selection.md).
Use `--recover-interrupted` to back up and retry abandoned trials after checking legacy processes.
`--through evaluation` stops after the final evaluation/model card. `--through release` also
packages and activates the initial shadow release. `--resume-release` verifies an existing freeze
and skips development tuning; `--start-pilot` actually starts the worker after release activation.
It does not enable future automatic model promotion. Do not start a second study or worker
while one is running. The worker holds a single-host lock. If the worker already runs separately,
start the dashboard/API without `--live-worker`.
The native launcher allows 120 seconds to load replay artifacts at startup; use
`--startup-timeout SECONDS` to adjust this for local disk performance. This startup allowance
does not relax the worker's 60-second live forecast deadline.

The worker retrieves at minute 50 and issues at the next UTC hour within a 60-second deadline,
using only observations and calendar vintages retrieved before that origin. There is no
interpolation, substitute model or historical backfill of missed live origins. A stopped or
sleeping machine is reflected in job availability after restart.
The hourly retrieval attempt is persisted before network access. Its HTTP retries are bounded;
exhausting them records an ingestion failure and the next scheduled hour can try again. Restarting
the worker does not restart an exhausted attempt every second. A missing forecast in final
evaluation produces an unavailable score, failed completeness gate and an experimental report.

```bash
python -m powercast.v2.cli health
python -m powercast.v2.cli reconcile
python -m powercast.v2.cli backup /absolute/local/path/backup.sqlite3
python -m powercast.v2.cli restore /absolute/local/path/backup.sqlite3 /new/path/live.sqlite3
python -m powercast.v2.cli rollback
```

Restore requires a new destination, verifies SQLite integrity, and does not overwrite a live
database. Stop services before changing their runtime location. Activation verifies checksums
and dependency versions before atomically replacing the active pointer; rollback restores the
previous verified package. Forecast records retain their original release IDs.

The `/live` API is separate from replay: catalogue, latest regional forecasts, saved forecast
details, observation-revision evaluations, health, and v2 research evidence. Dashboard workspaces
separate the live pilot, v2 development, final evaluation and the historical one-hour experiments.

Containers: `docker compose --profile live up --build` adds the worker. Populate the named runtime
volume with the verified registry and bootstrap data before expecting forecasts. Docker is not
available on the current host, so image execution is **not locally verified**. Linux CI includes
package building, Compose validation, image building and a container import smoke test.

## Teaching notes by stage

1. **Data and protocol.** We preserved source cadence, retrieval time and missing hours because
   hourly averages of partial data can be biased. Exact-slot and future-placeholder tests verify
   the rule. Exercise: remove one of four quarter-hour values and explain why the hourly mean is
   unavailable even when the other three values look reasonable.
2. **Features and folds.** We reused existing features with the two-hour availability calculation.
   Leakage tests change unavailable demand and assert unchanged inputs/predictions. Exercise:
   write the latest permitted demand timestamp for origins 10:00 and 11:00, then identify the
   168-hour rolling windows.
3. **Selection.** We compare complete temporal cohorts and give each region equal importance.
   Independent metric and paired-bootstrap tests reconcile the calculations. Exercise: compute
   WAPE for a small and large region and compare their equal mean with aggregate WAPE.
4. **Uncertainty.** Calibration uses only chronological out-of-sample errors that have arrived.
   Tests delay actual retrievals and expire old residuals. Exercise: explain why 199 residuals
   produce no interval, and why a wide interval can cover well while being unhelpful.
5. **Packaging and operation.** Immutable forecasts, observation vintages and scores are stored
   separately. Tests cover routing, concurrent idempotency, revisions, missed origins and backup/
   restore. Exercise: revise an actual in a disposable test database and confirm that the issued
   prediction and release ID remain unchanged.
6. **Final evaluation and pilot.** These stages remain pending until their real execution evidence
   exists. The generated model card and release decision report will explain the result. Exercise:
   distinguish statistical forecast quality, input availability and service availability; explain
   why seven days cannot establish winter/summer reliability.

## Learning: the information contract

The forecast origin is the reference time when a forecast is issued. A model forecasting
at 10:00 uses demand only through the 08:00 hourly bin. That bin ends at 09:00, leaving
one further hour for the source to publish and our worker to retrieve it. Targets run
from 11:00 through 10:00 the following day. The same rule must hold in development,
final evaluation and live operation.

**Exercise:** explain why using a value retrieved at 10:05 in a forecast labelled 10:00
would break the information contract, even if the observation itself belongs to 08:00.
