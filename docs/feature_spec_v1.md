# Leakage-safe feature specification v1

`feature_spec_v1` is the first operational predictor contract for the frozen 2017–2024
benchmark. Its machine-readable definition is `configs/feature_spec_v1.yaml`; the builder is
`powercast.features.builder`. It consumes only the validated RTE, Météo-France, and calendar
artifacts named by `configs/forecast_contract.yaml`.

## Matrix grain and labels

Each row is uniquely identified by:

```text
(origin_ts_utc, horizon_hours)
```

where `horizon_hours` is an elapsed UTC duration from 1 through 24 and:

```text
target_ts_utc = origin_ts_utc + horizon_hours
```

Every target UTC hour appears in 24 rows. The target, source-quality status, temporal-period
label, eligibility flags, and availability timestamps are metadata and are not in the predictor
allow-list. The full expected target grid is retained. Eight RTE October targets are missing
inside the 2017–2024 modelling period; the ninth is in the 2016 warm-up year. No target or
historical input is imputed.

## Operational predictors

| Group | v1 predictors | Availability rule |
| --- | --- | --- |
| Forecast key | horizon 1–24 | Known at origin |
| Target calendar | Europe/Paris hour, weekday, month, day of year, weekend, public/school holidays, cyclic encodings, UTC offset, DST fold | Scheduled/known in advance; derive local labels from `target_ts_utc` |
| Origin-relative load | 1, 2, 3, 24, 48, 168, and 336-hour lags | A load hour labelled `t` is usable only from `t + 1 hour` |
| Target-relative load | 24, 48, 168, and 336-hour lags | The lagged source hour plus one hour must be at or before the row's origin |
| Load windows | 3-hour mean; 24-hour mean/std/min/max; 168-hour mean/std | Complete UTC windows ending at `origin_ts_utc - 1 hour`; sample standard deviation uses `ddof=1` |
| Load change | latest available load minus origin-relative 24-hour lag | Both source hours must be available |
| Weather history | latest available temperature; 24-hour mean/min/max; 24-hour change | All sources end at or before `origin_ts_utc - 48 hours` |
| Weather climatology | prior-source mean for target Europe/Paris month-day and hour | Frozen once per target UTC year using a cutoff safe for that year's earliest origin |

The 48-hour weather delay is deliberately conservative because the historical climatology
archive contains observation timestamps but no per-observation publication timestamps. Realized
weather after the forecast origin is never an operational input.

The target-relative 24-hour load feature is structurally unavailable at horizon 24: its source
hour is the forecast origin itself, but that hour is not complete until one hour later. The value
therefore remains null and `load_target_lag_24h_is_available` is false. This is intentional
availability evidence, not a data defect. Downstream horizon-specific modelling must either use a
missing-aware estimator or omit that predictor for horizon 24; it must not fill it from the
future.

## Provenance and leakage evidence

The matrix carries row-level cutoffs:

```text
load_history_cutoff_ts_utc
weather_history_cutoff_ts_utc
weather_climatology_cutoff_ts_utc
max_feature_available_ts_utc
```

It also carries target-lag availability flags. A separate provenance table records every
predictor's source, source-timestamp rule, availability rule, and legitimate null reason. The
build fails if a key is duplicated, the origin/target relation is wrong, a feature cutoff is
later than its origin, an unavailable target lag contains a value, a label enters the predictor
allow-list, or an infinite predictor value is produced.

Automated tests additionally mutate all load and weather values that are future information for
a controlled origin and verify that none of its predictors changes. DST tests verify that the two
autumn Europe/Paris 02:00 folds remain distinct UTC targets with different offsets.

## Reproduction

Run the prerequisite audit and build:

```bash
uv run --no-editable powercast-feature-readiness
uv run --no-editable powercast-features build
```

The build writes:

```text
artifacts/features/feature_matrix_v1.parquet
artifacts/features/feature_spec_v1.json
artifacts/features/feature_provenance_v1.parquet
reports/feature_data_quality_v1.json
```

The resolved JSON stores the exact predictor allow-list, runtime library versions, and SHA-256
identities of the builder/contract code, feature configuration, frozen forecast contract, and
all three canonical input artifacts. The quality report records key uniqueness, coverage,
target eligibility, per-feature missingness, horizon completeness, and availability-test results.

The first annual climatology vintage has no prior eligible observation for 72 target-hour
groups (1,728 matrix rows): mainly local 29–31 December, plus one spring-DST group and the final
local 2018-01-01 boundary hour. Those climatology values remain null rather than using weather
that was not available at the vintage cutoff.

## Known historical limitation

The canonical RTE archive preserves the final consolidated/definitive value, not the exact
real-time value vintage visible at every historical origin. The load availability delay prevents
hour-boundary leakage, but it cannot reconstruct revisions that the source archive does not
preserve. This limitation is explicit in the frozen forecast-information contract and must be
reported with later backtest results.
