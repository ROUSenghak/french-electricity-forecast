# Regional classical-model benchmark v1

This development experiment compares the regional forecasts already explored in notebook 04
with fitted classical time-series models. It uses the same 12 continental regions, immutable
2017–2023 extracts, station mapping, calendar joins, and load/temperature feature definitions.
The national feature matrix and the protected 2024 regional source remain unchanged.

## Fixed first-milestone specification

| Model | Scope | Parameters |
| --- | --- | --- |
| Weekly naive | Each region | Target-relative UTC lag 168 hours |
| Ridge, calendar and load | Pooled, one model per horizon | Existing alpha 100 |
| Ridge, calendar, load and delayed weather | Pooled, one model per horizon | Existing alpha 100 |
| Ridge, calendar and load | Each region, one model per horizon | Alpha 100 |
| ARIMA | Each region, recursive horizons | (2,1,0), no trend |
| Daily SARIMA | Each region, recursive horizons | (1,0,0)(1,0,0,24), constant |

Classical orders are specified in advance as diagnostic baselines. They are not selected by
the pilot or claimed to be optimal for their model families. The Ridge alpha was previously
selected on 2021–2023 development data; it is reused rather than retuned. Per-region Ridge
provides a control for the difference between pooled and separate regional estimation.

## Origins, fitting and state updates

Every UTC-hour origin `o` predicts targets `o+1h` through `o+24h`. An hourly load labelled `t`
becomes usable at `t+1h`. All candidates fit parameters using targets no later than one hour
before the earliest forecast origin served in a fold, and never beyond the configured training
period. For a validation year beginning January 1 at 00:00 UTC, the earliest origin is December
31 at 00:00 UTC and the last fitting label is December 30 at 23:00 UTC.

This corrects a boundary issue in notebook 04, whose target-year training mask alone permits
some fitting labels after the earliest validation origins. The new runner recomputes Ridge
scores under the corrected cutoff. Earlier notebook outputs remain historical experiment
records; use this benchmark for the corrected comparison.

Classical parameters remain fixed within each fold. Independent region/model fits run in
three worker processes, each limited to one numerical-library thread. Their filtered states update as new load
observations become available, including during validation. This is permitted online history,
not validation-target parameter fitting. At origin `o`, filtering stops at `o-1h`; obtain 25
future steps and retain steps 2–25. The vectorized implementation uses causal filtered states
only and is tested against statsmodels' `get_forecast` on individual prefixes for all horizons.

The full UTC timeline is retained. Missing load is passed as missing observations through
the state-space model; it is never replaced in the input archive or feature history. Ridge
retains its existing complete-predictor training/forecast policy. Daily SARIMA's period is
24 elapsed UTC hours, which differs from French civil-day seasonality at DST transitions.
Weather retains the 48-hour availability assumption; future realized weather is prohibited.
Scaling statistics and Ridge preprocessors use only the permitted fitting labels/rows.

## Comparison and reporting

The full run uses expanding training targets beginning in 2017 and validation years 2021,
2022 and 2023. The embargo above applies in all folds. All 24 elapsed horizons and all 12
regions are evaluated. The pilot uses regions 11, 24 and 93 and the first seven UTC days of
2021 solely to test runtime and implementation; it is not a model-selection exercise.

Common eligibility is fixed from non-null targets and the existing full Ridge predictor
allow-list, including delayed weather. It does not depend on a candidate's success. Record
expected and returned forecasts separately; a model missing any common forecast is marked
incomplete and cannot be treated as a full-comparison winner. The optimizer first uses L-BFGS;
if it fails, Powell retries the identical likelihood from the returned parameters. Both attempts
are recorded. If neither converges, predictions remain missing, with no model substitution.

WAPE is the sum of absolute errors divided by the sum of absolute actual load, expressed as
a percentage. Also report MAE and RMSE in MW, signed bias (`prediction - actual`), regional
MAE in watts per resident, and the unweighted mean regional WAPE. Population is only a
reporting denominator. Aggregate metrics pool error components, not averages of horizon
WAPEs. Breakdowns cover region, horizon, validation year, season, local hour and public holidays.

Saved wide prediction tables contain one row per region/origin/horizon with actual load,
all six predictions, fold, population and common eligibility. They retain missing targets and
forecasts. Fit audits record label availability, runtime, fitted classical parameters, convergence
and warnings. The summary records source/code/configuration checksums and library versions.

## Reproduce

Run from the repository root with the existing development dependencies:

```bash
uv sync --locked
uv run pytest
uv run powercast-regional-benchmark --pilot
uv run powercast-regional-benchmark
uv run python scripts/run_regional_parameter_study.py
uv run python scripts/build_classical_benchmark_notebook.py
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/05_classical_model_comparison.ipynb
```

Outputs go to `reports/regional_classical_benchmark/pilot/` and `full/`. A nonempty output
directory is rejected to avoid mixing runs. Archive an earlier generated run before reproducing
it, or copy the YAML and change its output directory, passing `--config path/to/config.yaml`.
The comparison notebook reads the default full-run directory. Input downloads are never modified.

On this Mac, the installed `uv` executable runs under Intel emulation while Python can also
run natively on Apple Silicon. Keep dependency wheels and interpreter architecture consistent.
The full run uses an isolated native environment outside the iCloud-managed Documents
directory. Four geography-only packages were omitted from that environment; this benchmark and
its notebook do not import them. The project lockfile still retains the full development setup. An isolated environment containing
all locked dependencies was also verified under Intel emulation. To reproduce with that setup:

```bash
export UV_PROJECT_ENVIRONMENT=/private/tmp/powercast-classical-venv
uv sync --locked --link-mode copy
uv run powercast-regional-benchmark --config path/to/fresh-output-config.yaml
```

Use the same `uv` invocation to launch Python so it inherits the matching architecture.
Files marked `dataless` by macOS must be downloaded locally before checksums can be verified.

During implementation, a troubleshooting scan hashed the protected 2024 regional CSV and
displayed its header and timestamp prefix. No 2024 demand values were displayed, analyzed,
used for fitting or selection, or scored. The benchmark loader itself never opens that file.
The `protected_2024_opened` run field describes the benchmark runner, not that diagnostic scan.

The initial full comparison had one nonconverged SARIMA fit (Grand Est, validation year 2023).
It is preserved in `reports/regional_classical_benchmark/initial_attempt/`. The recovery script
reuses successful forecasts, retries only failed fits with the normal optimizer fallback, and
recomputes all affected metrics and coverage. It records the initial summary checksum and which
fits were retried. The normal benchmark command now includes this fallback automatically.

```bash
uv run python scripts/recover_classical_benchmark.py \
  --initial reports/regional_classical_benchmark/initial_attempt \
  --output reports/regional_classical_benchmark/full
```

As with a fresh benchmark, recovery requires a new output directory. It verifies the original
source/code checksums, allowing only the documented classical optimizer implementation to differ.

The full benchmark does not implement SARIMAX calendar regressors, Fourier/ARIMA models,
nonlinear models, retraining schedules or prediction-interval calibration. A separate bounded
parameter sensitivity study is described below. It does not change the six benchmark candidates.
All development results are post-selection evidence; 2024 remains excluded from selection.

## Visual evidence and bounded parameter sensitivity

Notebook 05 now includes a visual evidence section with:

- six-model observed/forecast and signed-error panels for three calendar-selected 2023 weeks;
- the same winter week at horizon 1, and a single-origin forecast over all 24 horizons;
- a shared-scale predicted-versus-observed density comparison;
- horizon error and differences, regional improvements, and validation-year stability;
- paired weekly WAPE differences, pooled from the exact same eligible observations;
- signed bias by French local hour and season;
- corrected-cutoff Ridge alpha curves and alpha-by-horizon sensitivity heatmaps;
- classical specification scores and fitting-cost comparisons;
- training-only one-step innovation histograms and autocorrelation diagnostics.

Figures use `src/powercast/evaluation/visual_evidence.py` and the existing research style.
Each exports a 300-DPI PNG and vector PDF under
`reports/regional_classical_benchmark/full/visual_evidence/`. The notebook contains the
interpretation and limitations next to each plot. `REGION`, `FOLD`, `WINDOWS`, and `ORIGIN`
control the example views; aggregate figures retain their stated full-benchmark scope.
Weekly windows are fixed by calendar, not selected by forecast error. Lines preserve grid
gaps and mask ineligible forecasts. The single-origin view distinguishes information available
at issuance from observations realized afterward.

Weekly comparisons aggregate absolute-error and actual-load sums before dividing. All 72
partitions reconcile with the full benchmark totals before complete UTC Monday–Sunday weeks
are plotted. Partial boundary weeks are saved but excluded from the distributions. The boxes
are descriptive distributions, not confidence intervals or independent-sample significance tests.
`weekly_metrics.csv`, `paired_weekly_summary.csv`, and `visual_evidence_validation.json`
retain the underlying values, denominator checks, and prediction checksums.

The separate parameter study is fixed in `configs/regional_parameter_study.yaml`:

| Study | Regions | Validation | Horizons | Candidates |
| --- | --- | --- | --- | --- |
| Ridge sensitivity | All 12 | Full years 2021–2023 | 1, 4, 12, 24h | Three Ridge variants, alphas 0.1 through 100,000 in powers of ten |
| Classical sensitivity | 11, 24, 93 | Full years 2021–2023 | 1, 4, 12, 24h | ARIMA(1,1,0), (2,1,0), (1,1,1); SARIMA(1,0,0)(1,0,0,24), (2,0,0)(1,0,0,24) |

Both reuse the existing preparation, corrected fitting cutoff, scaling, fixed parameters per
fold, common eligibility, and causal forecasting helpers. All training begins in 2017. The
classical study has a smaller region cohort than Ridge, so their aggregate scores must not
be combined into a model-family leaderboard. This is a bounded development sensitivity
analysis, not a nested validation estimate or an exhaustive order search. The benchmark's
alpha 100 and original orders are not automatically replaced by grid minima.

```bash
uv run python scripts/run_regional_parameter_study.py
uv run python scripts/build_classical_benchmark_notebook.py
uv run jupyter nbconvert --execute --to notebook --inplace notebooks/05_classical_model_comparison.ipynb
```

The study writes to `reports/regional_classical_benchmark/parameter_study/`. For a rerun,
choose a fresh output directory in a copied YAML and pass `--config path/to/config.yaml`;
update `STUDY` in the notebook to read that directory. Notebook execution only reads completed
experiments and regenerates plots, never retrains. The study records fit attempts, convergence,
training-label availability, per-region error components, classical forecasts, source/code
checksums, and runtime. A failed candidate remains incomplete and is marked FAILED in its
score heatmap. The optional artifact test independently reconciles classical predictions and
checks that alpha 100 reproduces the original benchmark on the four selected horizons.

Innovation diagnostics reconstruct standardized one-step training errors from the original
ARIMA/SARIMA fitted parameters for region 11 and the 2023 fold. The first 168 hours are
excluded as an initialization buffer. Missing hours remain on the UTC grid, and the ACF uses
conservative missing handling. These are not the dependent, overlapping multi-step forecast
errors; residual patterns motivate further investigation rather than automatically selecting
a model.

## References

- [Statsmodels rolling forecasts and state updates](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_forecasting.html)
- [Statsmodels missing-observation handling](https://www.statsmodels.org/stable/examples/notebooks/generated/statespace_sarimax_internet.html)
- [Multiple seasonality and harmonic regression](https://otexts.com/fpp3/complexseasonality.html)
