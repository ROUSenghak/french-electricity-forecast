# Which model am I looking at?

**Live forecasts use the verified active release.** The current initial release is LightGBM
using trial 36's selected settings. It contains 24 pooled models, one per forecast horizon,
shared across 12 regions. The model name, release ID, origin and latest input are shown together.

**Historical replay uses the frozen final-evaluation predictions.** This LightGBM specification
matches the selected method but its fitted trees were trained only on eligible pre-2024 labels.
The operational refit learned from newer validated labels. The models have different artifact
identities and their scores are not interchangeable.

**Ridge is a reference and an archived demonstration.** The final replay overlay uses the
regional Ridge predictions from the same 2024 evaluation. The original archived serving replay
uses an older one-hour-availability Ridge bundle on 2023. Do not compare those two contexts as
if their inputs and cohorts were identical.

## What enters the model?

Inputs are region identity and 15 numeric/calendar features: target hour and day-of-year cyclic
encodings, weekend/holiday/school-holiday/DST indicators, latest available demand, daily/weekly
lags, rolling means and recent change. Demand must be available through origin minus two hours.
Weather and population are not used by this active release. Future-weather models remain challengers.

## Why several training stages?

Development selected the specification using 2021–2023. Final evaluation froze it and tested
2024 once under the documented source-quality amendment. Calibration seed models predicted a
later 90-day period out of sample to provide realistic errors. The operational refit then used
newer eligible history to prepare live prediction models. None of the latter steps is permission
to tune against 2024 or silently change the feature rules.

Nominal 90% intervals use rolling absolute-error quantiles by region/horizon, requiring at least
200 eligible past residuals. Observations contribute only after availability. The bands do not
provide a distribution-free guarantee for dependent time series.

## Read the metrics correctly

- Mean regional WAPE gives regions equal importance; the development primary also averages
  region/year groups equally. Lower is better.
- Aggregate WAPE divides total absolute error by total absolute actual demand and is more
  influenced by high-demand regions. WAPE is an error ratio, not “percent accuracy”.
- MAE is typical absolute error in MW; RMSE gives large errors more weight. Signed bias shows
  average overprediction or underprediction and can hide cancelling errors.
- Interval coverage must be read with interval width/score and availability. Missing intervals
  are not successful coverage. Peak timing/magnitude errors apply to complete 24-hour curves.
- A single replay curve's metrics describe that curve. They do not replace the annual score.
- Live accuracy is conditional on matched actuals for saved forecasts. Scheduled-job availability
  separately counts missing forecasts and downtime. Empty or immature results are unavailable.

Trial 39 had the lowest development WAPE; trial 36 was selected under the predeclared 0.01
percentage-point simplicity tolerance. The frozen final test and its gates support a shadow
release. Neither one week of pilot data nor a lower observed error guarantees future performance.

## Teaching notes for consolidation

| Change | Why | Verification | Exercise |
| --- | --- | --- | --- |
| Live default and explicit identities | Prevent confusing Ridge replay with live LightGBM | Actual Streamlit reruns and active-release routing | Locate the model ID for a saved forecast |
| Saved 2024 replay with Ridge overlay | Compare the same historical information set | Saved-value parity, origin boundaries, corruption and role tests | Compare the first and last available curves |
| Live history and actual vintages | Observe revisions without rewriting issued forecasts | Synthetic delayed/revised actuals and immutable payload checks | Explain a changed score with an unchanged forecast |
| Separate performance periods | Keep selection evidence and live results distinct | Metric reconciliation and scope/coverage checks | Calculate WAPE and MAE for one curve |
| Human-readable status | Make current operation clear without reading JSON | Stale/absent worker and report/browser checks | Distinguish server health from data freshness |
| Independent report lifecycle | Keep visibility after training ends | Reporter lock and repeated refresh checks | Stop a test reporter and find the stale warning |

The [implementation verification record](control_tower_consolidation_verification.md)
identifies executed checks and any remaining limits.
