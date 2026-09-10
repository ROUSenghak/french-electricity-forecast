# Source-quality amendment and release execution

The current status is generated from execution artifacts in
[the release evidence index](../reports/regional_release_v2/index.html).
Development is complete. Its scores describe validation years 2021–2023, not final or live accuracy.
This document defines the amendment and execution procedure; it is not a live progress indicator.

## Scientific identity

The original `freeze.json` and failed `final_2024` attempt are preserved. Original scientific
source files are checksum-verified under `original_freeze_snapshot`. The linked
`source_quality_amendment_1.json` binds the preserved source, exact exception keys, approved code,
original evidence and separate `final_2024_amendment_1` destination. It never selects a new model.

A preliminary amended data audit exposed a pandas column-access error before fitting or scoring.
The first amendment and audit implementation are preserved under `amendment_history`; the corrected
amendment records that technical correction. The statistical method is unchanged.

The exception permits only the 24 original consolidated half-hours: 12 configured regions at
2024-12-31 23:00 and 23:30 UTC. These correspond to January 1, 2025 at 00:00 and 00:30 in Paris.
Unexpected statuses, different keys, duplicated exception records or another source checksum fail.
This is not permission to accept arbitrary consolidated test records or modify raw values.

## Data audit

The validated snapshot has 105,408 expected regional hours. There are 105,384 definitive complete
hours, 12 consolidated complete hours, and 12 missing hours. The existing spring DST quarantine
removes 24 malformed civil-label rows; absent autumn hours remain missing. Raw row count is not
unique-timestamp completeness. Nothing is imputed.

Aggregation completeness, source publication status and availability are distinct concepts.
Hourly quality provenance is saved beside the evaluation. The raw source stays immutable.

## Final procedure

Keep LightGBM trial 36 and regional Ridge alpha 100 unchanged. Fit only eligible 2017–2023 labels
available by 2023-12-31 00:00 UTC; latest permitted label is 2023-12-30 22:00 UTC. Keep all 24
horizons and the original 15 numeric/calendar features plus region identity.

Compute the primary results on the predeclared eligible cohort including the documented exception.
Compute definitive-only sensitivity results from the same predictions; this can exclude up to 288
forecast instances across 12 targets. Input eligibility and forecast-failure denominators do not
change. Never choose whichever cohort looks better. If gates disagree, retain experimental shadow
status. Report WAPE, MAE, RMSE, bias, coverage, peaks, paired seven-day bootstrap and interval evidence.

Calibration retains its rolling 90-day window, 200-residual minimum, higher empirical 90th quantile
and causal residual availability. Historical revised observations with a two-hour delay are an
availability assumption, not an archive of historical live retrievals. No distribution-free
coverage guarantee is claimed.

## Reproducible execution

Use the configured native Python 3.12 environment from the repository root.

```sh
python -m powercast.v2.cli amend
python -m powercast.v2.preflight
python -m powercast.v2.cli reports
python -u scripts/run_regional_release_v2.py --resume-release --through evaluation
```

`amend` is idempotent and verifies the existing amendment. It cannot silently reseal changed code.
The evaluation command resumes verified checkpoints without repeating development tuning.

To continue through the authorized local shadow pilot:

```sh
python -u scripts/run_regional_release_v2.py --resume-release --through release --start-pilot
```

The pipeline stops on software/data failures. Failed scientific gates retain experimental status;
no 2024 retuning occurs. Completed decisions and sensitivity/data-audit checksums are verified on
resume. Reports refresh during long stages and visibly mark stale status snapshots after two minutes.

## Operational readiness

The September 9 final evaluation completed with primary WAPE 3.6561% for LightGBM trial 36
and 4.8698% for regional Ridge. All declared gates passed; status is `validated_shadow`.
The definitive-only sensitivity also passed. This is historical evaluation evidence, not
proof of live availability. Current operational progress remains in the evidence index.

The first operational refit stopped while constructing its date grid: the start was timezone-free
and the end was UTC-aware. The correction makes the start explicitly UTC, without changing
the frozen model or final results. A regression test checks UTC alignment, unique hourly keys,
retained observations and unfilled gaps. Exercise: explain why a civil midnight without a
timezone is insufficient to identify a single instant.

Nine-day live bootstrap supplies recent lag history. Separate monthly backfill from 2025 onward
supplies the operational refit and calibration context. Missing source periods remain recorded;
completed complete-grid partitions resume without a new download. Real-time continuation is a
separate source vintage. Daily consolidated refresh records revisions during live operation.

Calibration checkpoints bind the historical input, model specification and fit cutoff. The package
contains calibration provenance, amendment, final decision, data audit and sensitivity evidence.
Activation uses the exact package receipt rather than the newest unrelated directory.

The worker fetches at minute 50 and issues at the next UTC hour, with a 60-second deadline and only
pre-origin snapshots. Missing inputs and sleeping hosts produce failures/missed origins. Forecasts
remain immutable. SQLite retains source status separately from completeness and observation vintage.

Pilot reporting counts all due jobs, successful jobs and unaccounted origins. A seven-day window has
2,016 regional jobs and up to 48,384 points. Elapsed days without job evidence do not constitute a
completed collection. The final horizons need extra time for actuals; seasonal reliability is not
established by one week.

## Learning notes

| Stage | What and why | Verification | Exercise |
|---|---|---|---|
| Amendment | Keep the original method while documenting a narrow data exception | Exact-key and checksum rejection | Explain why 24 half-hours become 12 hourly targets |
| Preparation | Separate completeness, publication status and availability | Real UTC/DST audit and synthetic slot tests | Explain how duplicate rows can hide missing timestamps |
| Evaluation | Reuse one prediction set for primary and sensitivity views | Independent metric reconciliation and fixed cohorts | Calculate regional WAPE and explain equal weighting |
| Calibration | Use only available out-of-sample residuals | Delay and minimum-count boundary tests | Explain why fitted residuals are unsuitable |
| Packaging | Bind specification, data and dependency identities | Roundtrip parity, checkpoint and rollback tests | Identify what changes during operational refitting |
| Pilot | Count every scheduled opportunity | Restart, missed-job, backup/restore and prospective records | Explain why conditional forecast coverage can exceed job availability |
| Reports | Distinguish current state from dated evidence | Snapshot-age warning, provenance and browser checks | Find the current stage without using a development score |

## References

- [RTE source and revision definitions](https://assets.rte-france.com/prod/public/2025-06/Eco2mix%20-%20Sp%C3%A9cifications%20des%20fichiers%20en%20puissance.pdf).
- [Temporal forecast evaluation](https://otexts.com/fpp3/tscv.html).
- [Transparent research-plan amendments](https://www.cos.io/blog/preregistration-plan-not-prison).
- [Selection bias and evaluation](https://www.jmlr.org/papers/v11/cawley10a.html).
- [Interval scoring](https://otexts.com/fpp3/distaccuracy.html).
