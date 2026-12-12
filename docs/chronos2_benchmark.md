# Chronos-2 zero-shot benchmark

**Idea.** Chronos-2 is a pretrained time-series model. We give it the last 30 days of each region's
hourly demand and ask for the next 24 hours, with no training or tuning on French data. The
question is whether it can compete with the platform's tuned LightGBM release.

## Method

| | |
| --- | --- |
| Window | Hourly origins 2026-09-11 00:00 to 2026-12-10 23:00 UTC (2,184 origins), 12 regions, horizons 1–24 |
| Why this window | It starts after the active release's fit cutoff (2026-09-09 20:00 UTC) and long after Chronos-2's release (Oct 2025), so neither model saw these targets |
| Information rule | Demand known through origin − 2 h for every model (v2 contract) |
| LightGBM | Active release `f050479d…`, used as packaged: no refit. Intervals come from its rolling 90-day residual calibration |
| Chronos-2 | `amazon/chronos-2` at revision `29ec3766d36d`, `chronos-forecasting` 3.0.0, torch 2.15.0, transformers 5.27.1. 720-hour context (the notebook's fixed choice), median plus 5 %/95 % quantiles |
| Baseline | Same hour one week earlier |
| Cohort | Rows where the release has complete inputs and the actual exists: 580,320 forecasts from 2,016 origins. The 2026-10-25 00:00 UTC DST-fold hour is missing in RTE data and removes 168 origins for all models |
| Data | RTE consolidated data through August, real-time (provisional) data from September |
| Score | Mean of the 12 regional WAPEs (lower is better), plus a paired 7-day block bootstrap |

## Results

| Model | Mean regional WAPE | Aggregate WAPE | MAE (MW) | RMSE (MW) | Bias (MW) | 90 % interval coverage | Interval width (MW) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Weekly naive | 7.77 % | 7.65 % | 322 | 485 | −153 | – | – |
| LightGBM release | 4.21 % | 3.94 % | 166 | 236 | +5 | 83.9 % | 602 |
| **Chronos-2** | **3.69 %** | **3.48 %** | **146** | **216** | −30 | 85.8 % | 550 |

Chronos-2 minus LightGBM: 95 % paired bootstrap interval −0.88 to −0.19 percentage points.

| Aggregate WAPE by target month (UTC) | Sep | Oct | Nov | Dec (1–11) |
| --- | --- | --- | --- | --- |
| LightGBM | 2.94 % | 3.50 % | 4.28 % | 5.02 % |
| Chronos-2 | 2.24 % | 3.12 % | 4.13 % | 3.95 % |

## Observations

- Chronos-2 has lower WAPE than the release in all 12 regions, in every month and at all 24
  horizons (aggregate WAPE h1 2.10 % vs 2.79 %, h24 4.34 % vs 4.63 %). The paired interval
  excludes zero. The monthly and per-horizon figures pool all regions (aggregate WAPE); the
  headline score is the mean of the 12 regional WAPEs.
- The gap is largest at short horizons, where recent dynamics matter most. It is smallest in
  November, when demand rises into winter.
- Both models are worse than on the protected 2024 test (LightGBM 3.66 %). This window covers the
  autumn rise in demand and uses provisional actuals.
- LightGBM's interval coverage (83.9 %) is below the 85–95 % band used as a release gate.
  Chronos-2's native quantiles reach 85.8 % with narrower bands. Both fall short of the nominal 90 %.
- Chronos-2 slightly under-forecasts (−30 MW); LightGBM is nearly unbiased.

## Limitations

- One season (Sep–Dec 2026) and one context length. This is evidence for a challenger, not a
  release decision. Promoting it would need the v2 protocol: frozen choice, a protected period
  and a shadow pilot.
- Actuals from September onward are RTE real-time values and may be revised.
- The original [Colab notebook](../notebooks/07_chronos2_zero_shot.ipynb) compared Chronos-2
  with quick Ridge/LightGBM models trained on six months of 2023. Those baselines are much weaker
  than the release, and its 2023 vs 2026 comparison mixes seasons. Use this note for the platform comparison.
- Inference needs `torch`. On an Apple M-series Mac (MPS) the 26,208 series take about 8 minutes.

## Reproduce

```bash
uv run --with chronos-forecasting==3.0.0 --with torch==2.15.0 --with transformers==5.27.1 \
    python scripts/run_chronos2_benchmark.py --end 2026-12-12T00:00Z
```

The script reads the active release from the local runtime and verifies its checksums. It
downloads RTE data into `artifacts/chronos2/raw/` with retrieval metadata, then writes
`hourly.parquet`, `chronos2.parquet`, `predictions.parquet` and `summary.json` (Git-ignored).
Chronos-2 runs in a child process because torch and LightGBM load incompatible OpenMP runtimes on macOS.
The adapter `src/powercast/models/chronos2.py` is tested in `tests/models/test_chronos2.py`.

[`chronos2_evidence.json`](chronos2_evidence.json) is the committed record of this run. It holds
the full summary, checkpoint, versions and hardware, plus SHA-256 checksums of the raw downloads
and outputs. Reproducibility checks:

- Scores recomputed directly from `predictions.parquet` match the summary.
- A rerun of 24 origins with the pinned checkpoint matched the saved Chronos-2 forecasts within 0.001 MW.
- Repeated RTE downloads produced identical hourly values; only the raw export byte order differed.
- The run needs the active release package `f050479d…` from the local runtime, which is not in Git.
  Later RTE revisions of real-time values could change the scores slightly.
