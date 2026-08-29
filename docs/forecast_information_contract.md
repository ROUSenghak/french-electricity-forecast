# Forecast information-availability contract v1.0

This document freezes the semantics required before feature engineering. The machine-readable
authority is `configs/forecast_contract.yaml`; `powercast-feature-readiness` validates it and
the canonical inputs.

## Forecast key

The system issues one forecast batch per elapsed UTC hour. For origin `o`, it predicts target
hours `o + 1h` through `o + 24h`. Both origin and target are timezone-aware UTC timestamps.
The target timestamp labels the start of an elapsed UTC-hour bin. French local time is derived
only after converting the target timestamp to `Europe/Paris`.

This definition always contains 24 elapsed horizons, including on French 23- and 25-hour DST
dates.

## Availability rules

| Information | First operational availability | Status |
| --- | --- | --- |
| RTE hourly load labelled `t` | `t + 1 hour` | Frozen v1 rule |
| Météo-France hourly observation labelled `t` | `t + 48 hours` | Conservative v1 assumption |
| Public/school calendar for target date | Known in advance | Frozen v1 rule |
| Future realized weather | Never operationally available | Prohibited |
| Target load | Label only; never a feature for its own origin/horizon | Prohibited |

RTE publishes its real-time national dataset every 15 minutes. Because the canonical hourly
target uses the `:00` and `:30` readings, waiting until the following UTC hour ensures both
source observations have occurred and a subsequent refresh has been possible. Historical
feature values are nevertheless consolidated/definitive vintages, because the archive does
not retain the exact real-time value visible at every historical origin. This is a documented
vintage proxy, not a point-in-time reconstruction.

Météo-France states that files for the two most recent years are refreshed daily, but the
historical bulk archive does not supply a publication timestamp for each observation. The
48-hour lag is therefore a deliberately conservative project assumption. It must not be
described as a measured Météo-France latency. A later operational observations API with
insertion timestamps may replace this proxy without changing the core availability invariant.

Official evidence:

- [RTE real-time éCO2mix](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/)
- [RTE consolidated/definitive éCO2mix](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/)
- [Météo-France hourly climatology](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires)

Every observational feature must carry or derive an availability timestamp satisfying:

```python
available_timestamp <= origin_ts_utc
```

This check must be applied per horizon. For example, target-relative `load_lag_24h` is
available for horizons 1–23, but at horizon 24 it refers to the load hour starting exactly at
the origin; that hour is not complete until one hour later and must therefore remain missing.
Origin-relative rolling windows may end no later than the load hour labelled `origin - 1h`.

## Missingness and target quality

- Keep the full canonical target grid.
- Never impute a target or historical load value in v1.0.
- Propagate missing lag and rolling-window inputs; feature eligibility is decided downstream.
- Fit the primary benchmark only on definitive, non-null targets.
- Evaluate the primary benchmark only on definitive, non-null targets.
- Retain the final consolidated target in canonical data, but exclude it from the primary
  definitive-only benchmark.

## Temporal validation

Rows are assigned to folds by `target_ts_utc`, never randomly:

| Fold | Training targets | Validation targets |
| --- | --- | --- |
| A | 2017–2020 | 2021 |
| B | 2017–2021 | 2022 |
| C | 2017–2022 | 2023 |
| Final | 2017–2023 | 2024 |

Preprocessors, scalers, encoders, imputers, feature selection, and hyperparameters may be fit
only from the training portion of each fold. The nine RTE missing hours remain explicit; the
seven development gaps and one final-test gap cannot enter fitting or metrics as targets.

## Weather experiments

The operational experiment may use only lagged observations satisfying the 48-hour rule,
calendar information, and leakage-safe load history. It has no future weather input yet.

A later oracle experiment may use realized target-time weather only if every output is
labelled `ORACLE / NON-DEPLOYABLE`. A deployable future-weather experiment requires a separate
archive of forecast issue time, model run, lead time, and valid time; that dataset is not yet
present.

## Holdout and external case study

The 2024 target period remains the single final benchmark. The 2026 heatwave case study is
external descriptive evidence and is prohibited from selecting features, transformations,
models, hyperparameters, or missing-value rules.

## Readiness gate

Run:

```bash
uv run powercast-feature-readiness
```

The command fails on timestamp ambiguity, duplicate or incomplete canonical grids, missing
calendar coverage, insufficient warm-up history, operational future-weather permission,
imputation permission, invalid folds, or accidental use of case-study artifacts. A successful
run writes `reports/feature_engineering_readiness.json`.
