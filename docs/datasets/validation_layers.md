# How to use the four validation layers

For current execution and the audited 2024 boundary exception, see the
[source-quality amendment](../source_quality_amendment.md) and
[current evidence index](../../reports/regional_release_v2/index.html).
The original definitive-only failure remains a historical audit record.


This guide updates the dataset reference for the current **regional release v2**. It documents the existing Python implementation and identifies gaps without changing model code, thresholds, raw observations or experiment results. The national specification and earlier one-hour regional experiments remain separate contracts.

The regional task forecasts twelve configured regions at hourly UTC origins, for horizons +1 through +24, using mean hourly demand in MW. Demand inputs must be available through **origin minus two hours**. Development uses 2017–2023; validation years are 2021, 2022 and 2023. The v2 final-evaluation loader requires a method freeze before accessing regional 2024 targets.

## Four questions, in order

1. **Schema and structure:** Is this the expected kind of dataset, with the right fields, keys, types and time grid?
2. **Data quality:** Are its observations complete, valid, interpretable and traceable?
3. **ML-specific checks:** Could these inputs and fitted parameters actually have been available for this forecast, and is the evaluation fair?
4. **Pipeline validation gates:** Given the check results, which downstream action is allowed, withheld or recorded as a failure?

## Read status labels precisely

**Enforced** means a code path rejects invalid inputs or prevents an invalid operation. **Tested** means a named automated test exercises a behaviour; it does not establish that every production batch passes. **Diagnostic** means evidence is recorded for interpretation without a declared automatic rejection threshold. **Proposed** means the improvement is not yet implemented as a comprehensive automated control.

Implementation status and execution status are different. A final-evaluation gate can be implemented and tested while the real final evaluation remains pending. The snapshot accompanying this guide records observed artifact state; the historical appendix retains its original 29 August 2026 evidence date.

## Failure dispositions

**Block** the affected operation when its contract cannot be met. **Quarantine or invalidate** malformed source rows/hours while retaining the raw source and a complete missing-value grid. **Exclude from eligibility** only according to input/actual rules declared before predictions. **Record and investigate** diagnostic anomalies without inventing a rejection threshold. A failed forecast must never disappear from its model's coverage denominator.

# Layer 1: Schema and structure checks

**Purpose:** establish that a table represents the intended objects before interpreting its values. A table can have plausible-looking numbers and still be invalid because its keys or timestamp grain are wrong.

## L1-01. Required fields and types

The raw regional adapter consumes `code_insee_region`, `date_heure` and `consommation`; the feed request also selects local `date`, `heure` and source `nature`. Missing required fields prevent processing. Region identifiers are normalized to two-character strings. Timestamps are parsed in UTC and demand is converted to numeric values.

The canonical regional hourly key is **(region_code, target_ts_utc)**. Its target is `target_load_mw`, in MW. In current development Parquet metadata, the region is a string, the timestamp is `timestamp[ns, tz=UTC]`, and demand is a double. Null demand is permitted so an absent observation remains on the timeline.

**Enforced in part:** the adapters and feature builder require named fields and check critical timestamp/key conditions. The repository does not have a single exhaustive schema validator asserting every field's dtype, Boolean domain and unit at every boundary. The document's expected schema is not a claim that such a framework already exists.

## L1-02. Grain, uniqueness and chronology

`validate_hourly` rejects an empty frame, duplicate region/time keys, a non-UTC-nanosecond timestamp dtype, or a regional index that differs from the complete ordered hourly grid between its first and last timestamp. Missing observations belong in rows with null values; missing rows break elapsed-hour shift semantics.

Region membership is checked by the raw adapter. Serving also checks the expected regional context. These controls are complementary: hourly-grid validation alone does not prove that all twelve required regions are present.

## L1-03. Calendar joins

Join each target's **Paris local date** to one calendar-day record, a many-to-one relationship. Duplicate calendar dates or missing required holiday labels cause failure. A UTC timestamp is not a civil date: 23:00 UTC can belong to the following local day. Calendar joins must preserve the region-hour grain and row count.

**Implementation:** `src/powercast/v2/data.py` (`aggregate_raw`, `attach_calendar`) and `src/powercast/v2/features.py` (`validate_hourly`, `origin_features`). The exported schema snapshot reads Parquet metadata only; it is an observed structure, not proof of all value-level constraints.

# Layer 1: Feature and storage contracts

## L1-04. A supervised forecast row

The feature-table key is **(region_code, origin_ts_utc, horizon_hours)**, with `target_ts_utc = origin_ts_utc + horizon_hours`. Horizons must belong to 1–24. Each horizon file contains one row per region/target hour. The `year` field is the target's UTC year, not necessarily the origin's year.

The core model allow-list contains **15 numeric predictors plus region_code**: eight target-calendar features and seven demand features. `target_load_mw`, timestamps, year and eligibility flags are metadata/labels, not predictors. Existing temperature columns in the development frame do not automatically enter a model.

| Field group | Expected meaning |
| --- | --- |
| Region and time keys | String region; UTC origin and target; integer horizon 1–24 |
| Calendar predictors | Four cyclic numeric coordinates and four Boolean flags |
| Demand predictors | Four lags, two complete rolling means and one change feature |
| Eligibility | Boolean `input_eligible`; Boolean `eligible` including actual availability |

## L1-05. Operational grain is different

An observation vintage is keyed in SQLite by **(region, target, source_id)**. Retrieval time, value, quality, cadence and source kind are retained separately. A later revision is another vintage, not an update to the earlier row.

A forecast payload contains 24 horizon points and retains its release identifier. Its digest includes origin, region and release, while the store enforces **one issued payload per (origin, region)**. Activating another release must not overwrite that issued forecast. Evaluations are keyed by forecast, target and actual source vintage.

**Enforced:** SQLite uniqueness constraints and no-update triggers for issued forecasts and observation vintages. Evaluations are versioned by their actual source. This describes the supported application behaviour, not a claim of an externally immutable database against all direct filesystem/database access.

## A structure check does not certify semantics

A float column named `target_load_mw` can still contain incorrectly converted kW or energy totals. MW is established by source and transformation contracts; there is no universal automatic unit-inference test. Explicit all-field schema/unit contracts remain a documented improvement opportunity.

**Evidence:** `src/powercast/v2/runtime.py`; `test_forecast_immutability_revisions_and_delayed_evaluation`; `test_concurrent_idempotency_and_multiregion_routing` in `tests/models/test_live_v2.py`.

# Layer 2: Completeness and observation validity

**Purpose:** determine whether structurally valid rows provide usable measurements. The governing rule is complete elapsed-hour observations without load interpolation.

## L2-01. Resolution-aware hourly aggregation

Cadence is a source/partition contract, not a property inferred from an incomplete hour. A 15-minute source requires exactly **:00, :15, :30 and :45**. A 30-minute source requires exactly **:00 and :30**. Duplicate timestamps, off-grid slots and incompatible extra slots invalidate the affected hour.

For complete equal-duration slots, hourly mean MW is the arithmetic mean. Four values of 1,000, 1,200, 1,400 and 1,200 MW produce 1,200 MW. Three of those values do not form a complete hour. Two quarter-hour observations at :00 and :30 cannot be reinterpreted as a complete half-hour source.

**Failure action:** retain the hourly row with missing target and record incomplete/invalid counts. Reject unsupported cadence or invalid interval arguments. Do not average only the available slots or infer a new cadence to rescue the hour.

## L2-02. Numeric values and source quality

Unknown regions, unparsable timestamps, infinite demand and negative demand trigger source-processing failure. Null or nonnumeric consumption converted to missing cannot contribute a complete slot. Zero is nonnegative and is not rejected solely by a positive-demand assumption.

For operational aggregation, `target_quality_status = complete` means slot completeness; it does **not** mean RTE has declared the observation definitive. `source_kind` distinguishes provisional and consolidated feed paths. Raw downloads preserve source fields such as `nature`; historical development and final-evaluation loaders additionally enforce their definitive-label policy.

## L2-03. UTC/DST consistency

Where local source labels exist, they must match the timestamp converted to Europe/Paris. The narrow known spring-clock anomaly is quarantined; correctly represented autumn repeated civil hours remain distinct UTC observations. An absent source hour stays missing and is never manufactured by deduplication or interpolation.

**Tests:** `test_hourly_aggregation_requires_complete_expected_slots`, `test_quarter_hour_gaps_cannot_masquerade_as_half_hour_source`, `test_dst_repeated_civil_hour_preserves_distinct_utc_observations`, and `test_known_spring_labels_are_quarantined_before_slot_validation` in the v2 test modules.

# Layer 2: Provenance, freshness and quality evidence

## L2-04. Content and retrieval provenance

Downloads are written to new immutable raw paths with SHA-256 checksums, retrieval times, source URL, available HTTP date/last-modified/ETag values, source kind and processing version. A missing source HTTP header is not fabricated. Checksums identify content changes; they do not establish physical accuracy.

Source revisions are retained as vintages. Compare operational and consolidated observations on overlapping region-hours, recording value and cadence differences. Do not claim that a quarter-hour real-time reconstruction and a half-hour definitive historical target are identical measurements merely because their hourly keys match.

## L2-05. Freshness must use observed, complete hours

Future timestamp placeholders with null consumption must not advance the latest complete-observation timestamp. An hour must be complete and have ended by retrieval to establish usable freshness. Serving then applies the stricter origin-time information contract: only vintages retrieved before the origin are available.

The live gate requires the complete demand history needed by the declared feature windows. There is no newly invented generic “less than 24 hours old” threshold in this document. A single fresh observation cannot compensate for a gap inside the required seven-day context.

## Existing development evidence

The recorded regional development quality report covers 2017–2023: **736,128 region-hour rows**, **736,044 observed targets**, **84 missing targets**, and **168 quarantined spring civil-label rows**. These are saved preparation counts, not a new live-source assessment. Independent historical reaggregation reports exact hourly parity, including missing values, for all seven annual partitions.

Missing source observations propagate into lag and rolling-window eligibility. Therefore the number of unusable supervised examples is greater than the number of missing targets. Report both source completeness and forecast-input eligibility, with their own denominators.

## Proposed diagnostics, not automatic rejection rules

Per-region anomaly/ramp thresholds and statistically governed distribution-drift alerts are not comprehensive enforced gates in the current v2 pipeline. Future checks should account for season, hour and region. Extreme genuine demand should not be deleted just because it falls outside an arbitrary global range.

**Sources:** `development_data.json`, `development_exploration.json`, `historical_aggregation_reconciliation.json`; `sources.archive_download`, `sources.fetch_demand`; `test_future_placeholders_do_not_establish_freshness` and `test_download_retry_and_immutable_retrievals`.

# Layer 3: Information availability and training isolation

**Purpose:** distinguish clean data from data that are legitimately usable for machine learning at a particular forecast origin. A fully populated, well-typed dataset can still leak the future.

## L3-01. Two-hour availability and complete lookback

At origin o, demand inputs can use timestamps no later than **o − 2 hours**. The 24-hour rolling mean spans o − 25 through o − 2; the 168-hour rolling mean spans o − 169 through o − 2. The full serving context includes future calendar rows through o + 24, with future load explicitly masked.

An input retrieved at 10:05 cannot support an issue labelled 10:00, even when the measurement belongs to the 08:00 bin. The feature code masks unavailable demand; tests change future observations and check that permitted features/forecasts do not change. This is an invariance test, not merely a timestamp-column check.

Historical definitive data lack full original publication vintages. The historical two-hour allowance is an explicit proxy assumption. Live as-of retrieval filtering is stronger evidence of what was available; it does not retroactively establish historical publication times.

## L3-02. Predictor allow-list and future-known attributes

The core 15-feature allow-list excludes population and future realized weather. Target-hour calendar attributes are usable only with valid calendar coverage. A separate lagged-weather challenger uses a 48-hour delay and matched cohorts; it is not automatically a core deployable model. The isolated 2026 case study must not influence the protected benchmark's selection rules.

## L3-03. Expanding folds and training-only preprocessing

Validation uses target years 2021, 2022 and 2023. For year Y, the fit cutoff is 1 January Y minus 24 hours, and a fitted label is eligible only when **target timestamp + 2 hours ≤ cutoff**. For validation 2021, the latest permissible training label is 30 December 2020 at 22:00 UTC.

Scalers, encoders, Ridge coefficients, classical normalization/parameters and LightGBM regional training weights are fitted from the current training partition. Validation observations may become later lag inputs once available; that does not authorize refitting with future labels. The real regional 2024 final loader checks the freeze before reading its protected source.

**Evidence:** `features.origin_features`, `study.training_rows`, `estimators.fit_tabular`, `data.load_final_hourly`, `protocol.require_freeze`; tests `test_two_hour_information_contract` and `test_training_embargo_and_protected_gate`.

# Layer 3: Evaluation eligibility, calibration and parity

## L3-04. Define the cohort before seeing predictions

`input_eligible` requires all required numeric inputs to be finite. `eligible` additionally requires an observed target. A model's missing output must not change either mask. Missing predictions on the eligible evaluation cohort make point metrics unavailable; forecast completeness is separately checked even when an actual has not arrived.

The primary comparison calculates WAPE for each region/year and averages those ratios equally. MAE, RMSE, signed bias and aggregate WAPE retain complementary error information. Model comparisons must match keys, targets and eligibility, rather than quietly scoring each model on whatever rows it returned.

Overlapping predictions are forecast instances, not extra realized consumption. Forecast coverage conditions on eligible inputs; operational job availability also includes missing inputs, stale sources and missed origins. These denominators must not be conflated.

## L3-05. Calibrate only on available out-of-sample errors

Intervals use the previous 90 days of eligible absolute forecast errors, separately by region and horizon. A residual becomes available at the later of target + 2 hours and actual retrieval time when known. At least 200 residuals are required; otherwise the interval is unavailable, without silently preventing a valid point forecast.

Seed from chronological historical predictions, not fitted-training residuals. Expire old residuals even during data gaps. Evaluate nominal 90% bands with empirical coverage, width and interval score; do not claim distribution-free coverage for dependent time series.

## L3-06. Training/serving and artifact consistency

Packaging compares batch feature construction with origin-serving features and checks predictions after serialization/reload, using `rtol=1e-10` and `atol=1e-8` for the reference parity check. Feature-cache and package checksums guard against mismatched data or implementation. Hash agreement certifies identity, not statistical model quality.

**Test evidence:** `test_equal_region_scoring_and_failures_not_hidden`, `test_missing_prediction_not_hidden_by_missing_actual`, `test_actual_retrieval_controls_interval_availability`, `test_interval_score_independently_reconciles`, and `test_packaging_compares_batch_and_serving_paths`.

**Diagnostic extension:** MASE/RMSSE or drift diagnostics could supplement the current evidence. They are not implemented selection gates in this release. New metrics must not be used to retroactively change the declared winner after protected outcomes are inspected.

# Layer 4: Scientific pipeline validation gates

**Purpose:** connect check results to allowed transitions. A gate specifies when it runs, its condition and its failure action. This document describes the existing gates; it does not execute training or open final-evaluation targets.

## G1. Source-to-hourly gate

**When:** ingestion or historical preparation. **Require:** recognized source contract, valid timestamps/regions, explicit cadence and valid complete slots. **Failure:** block invalid source requests/measurements; invalidate or quarantine affected rows/hours as specified in Layer 2. Keep missing hourly rows and raw evidence. Do not “repair” demand by interpolation.

## G2. Hourly-to-feature gate

**When:** feature preparation or serving. **Require:** correct region-hour grid, valid calendar joins and causal feature calculation. **Failure:** reject malformed context; mark rows with unavailable inputs ineligible. Existing feature-cache identities must match the code and development dataset when verified before freeze.

## G3. Development-to-freeze gate

**When:** selecting the release specification. **Require:** 40 completed LightGBM trials, three finalists, full declared comparison artifacts and a complete regional Ridge reference. **Failure:** withhold the freeze when required evidence is absent or inconsistent. A candidate with missing forecasts remains documented and is ineligible for selection; its failures are not discarded.

## G4. Protected-evaluation access gate

**When:** before the v2 final loader reads regional 2024 demand. **Require:** an existing valid freeze with matching protocol, scientific code, dependency and applicable evidence/data hashes. **Failure:** raise an error before protected-source access. The source must also pass its checksum and definitive-label checks after access is authorized by the freeze.

## G5. Final release-quality gate

**When:** the frozen method's final evaluation. **Require:** complete eligible predictions; a favourable paired 95% interval for a more complex replacement; no region with more than 5% relative WAPE degradation against regional Ridge; nominal interval coverage within 85–95% overall and by region.

**Failure disposition:** record `experimental_shadow` rather than `validated_shadow`. This does not retune on 2024 or declare a successful release. Experimental shadow operation is distinct from a validated model claim. The one-time evaluation, packaging and real pilot remain dependent on actual completed evidence.

# Layer 4: Packaging and operational gates

## G6. Package-to-activation gate

**When:** packaging, activation or rollback. **Require:** supported regions/horizons, frozen specification, reference feature/prediction parity, calibration provenance and verified artifact identities/dependencies. **Failure:** reject the package or activation. An atomic pointer update prevents partial activation; rollback selects a previous verified release.

## G7. Origin-to-issued-forecast gate

**When:** each scheduled hourly issue. **Require:** an active package created before the origin, fitted parameters available at that origin, snapshots retrieved before the origin and complete required history through o − 2. A region must produce exactly 24 finite point predictions within the 60-second issue window.

**Failure:** record a per-region failed or missed attempt. Do not substitute another model, interpolate missing load or backdate a forecast using information obtained after downtime. Fetch attempts at minute 50 have bounded HTTP retries and persisted attempt state; restart does not cause unlimited immediate retries.

## G8. Issued-forecast-to-evaluation gate

**When:** actual observations or revisions arrive. **Require:** a saved immutable forecast and a distinct identified actual vintage. **Failure:** keep evaluation pending when an actual is absent; preserve failures and provisional/revised distinctions. Later actuals must not rewrite the issued curve or its release identifier.

## G9. Pilot-evidence and recoverability gate

**When:** assessing local operation or restoring storage. **Require:** actual elapsed pilot evidence for the required seven consecutive days, with missed jobs and source/host downtime visible. SQLite restore uses an integrity-checked backup and a new destination. No simulator or historical replay satisfies the elapsed-time requirement.

**Status discipline:** implemented worker/API/dashboard behaviour is not proof of an active forecasting release. Passing tests is not proof of seven-day availability or seasonal accuracy. Container execution is not claimed here; the existing local verification record explicitly reported Docker unavailable.

**Evidence:** `registry.py`, `worker.py`, `runtime.py`; tests for atomic activation/rollback, missing releases, complete inputs with regional failures, retry persistence, missed origins and backup/restore in `tests/models/test_live_v2.py`.

# Evidence, commands and implementation gaps

## A small verification workflow

The documentation build reads current code, saved quality reports and **Parquet schemas/metadata**. It does not rerun historical data preparation, train models, invoke the final loader or fetch operational data. The standalone schema export is an inventory, not a comprehensive certification of every raw observation.

Use the existing focused tests to exercise the current v2 controls:

`python -m pytest tests/models/test_release_v2.py tests/models/test_release_execution_v2.py tests/models/test_live_v2.py -q`

These tests use synthetic fixtures, temporary stores and controlled adapters. They include protected-access and final-evaluation behaviour without opening the real protected regional targets. The verification record accompanying this edition gives the actual result and warning count; do not infer a pass solely from this command appearing in a document.

The historical national readiness command `powercast-feature-readiness` belongs to the earlier national information contract. It is not a replacement for v2 validation. The v2 CLI commands `freeze`, `final`, `refit` and `activate` are pipeline transitions with side effects, not harmless generic dataset checks; they were not run for this documentation update.

## Source map

| Source, relative to the repository | Responsibility |
| --- | --- |
| `configs/regional_release_v2.yaml` | Declared regional scientific and operational rules |
| `src/powercast/v2/data.py`, `features.py` | Aggregation, calendar join, hourly grid and causal features |
| `src/powercast/v2/study.py`, `estimators.py` | Training boundaries, feature caches and fitting isolation |
| `src/powercast/v2/metrics.py`, `evidence.py` | Eligible scoring, intervals, comparison and release decisions |
| `src/powercast/v2/protocol.py`, `registry.py` | Freeze integrity, packaging and activation |
| `src/powercast/v2/runtime.py`, `worker.py`, `sources.py` | Vintages, immutable issues, scheduling and source provenance |

## Improvements still proposed

An exhaustive all-field schema/domain validator, versioned anomaly/drift thresholds, and a unified machine-readable gate ledger would improve visibility. Existing checks are distributed among adapters, exceptions, reports, tests, manifests and job records. This four-layer guide organizes them conceptually; it does not falsely present a newly implemented centralized validation service.

# Learning examples and historical appendix

## Follow one failure across the layers

**Example A: one missing quarter-hour.** The expected columns and timestamps can pass Layer 1. Layer 2 finds only three of four required observations, so the hourly target becomes missing. Layer 3 then marks affected lag/rolling examples ineligible. Layer 4 withholds a live issue when the required history is incomplete and records the failure. The correct response is neither a three-slot average nor silent interpolation.

**Example B: tomorrow's measured temperature.** Its schema and numerical range can pass Layers 1 and 2. It fails Layer 3 because the observation is unavailable at the forecast origin and is outside the core allow-list. A high apparent validation score cannot make that feature legitimate.

**Example C: all predictions are finite but one region degrades.** Structural and data-quality checks may pass. A complete comparison can still fail G5 when a region's relative WAPE degradation exceeds the declared 5% threshold. Clean inputs and functioning software do not guarantee an acceptable model.

## Exercise

At a 10:00 UTC origin, list the latest allowable demand bin, the beginning of the seven-day rolling window and whether an 08:00 observation retrieved at 10:05 can be used. Then explain why 100% forecast coverage on eligible inputs does not imply 100% availability across all scheduled origins.

**Answer:** latest bin 08:00; rolling window starts at o − 169 hours; the 10:05 retrieval is unavailable for the 10:00 issue. Conditional forecast coverage omits times with unusable inputs, while operational availability must expose those failures and downtime.

## Part B: preserved dataset dictionary

The following 25 pages are the **unchanged 29 August 2026 dataset reference**. They preserve the original national dataset portfolio, variable dictionaries, source examples, one-hour feature contract, lineage and isolated 2026 case study. Their table of contents and printed page numbers refer to that historical appendix's own numbering.

The appendix is not relabelled as a current regional v2 validation result. Where its national/one-hour rules differ from the regional release, use the explicitly labelled contract for the task. Current v2 implementation and evidence are described in Part A and its machine-readable source snapshot. Keeping both scopes visible prevents historical documentation from silently becoming today's serving contract.

**What changed:** this four-layer guide and its evidence/source map. **Why:** distinguish structural validity, observation quality, ML legitimacy and allowed pipeline actions. **Verification:** focused tests plus a rendered PDF review; the archived source PDF and appended page contents are checked for preservation.
