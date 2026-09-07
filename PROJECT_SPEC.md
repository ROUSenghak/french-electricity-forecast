# French Electricity Demand Forecasting Platform

## Project Specification

**Status:** v0.1
**Project type:** Final-year ENSAE portfolio project
**Domain:** Time-series forecasting, machine learning, data engineering, ML engineering
**Primary forecasting horizon:** 24 hours
**Geographical scope:** Metropolitan France, national electricity demand

---

# 1. Project Objective

The objective of this project is to build a reproducible end-to-end system for forecasting French electricity demand.

The central research question is:

> **Using only information that would have been available at the forecasting cutoff, how accurately can French electricity demand be forecast over the next 24 hours?**

The project is not limited to training a forecasting model. It covers the complete workflow:

**official data → reproducible ingestion → validation → PostgreSQL → feature engineering → forecasting → temporal backtesting → error analysis → API → dashboard → testing → Docker → CI**

The final system should demonstrate both sound forecasting methodology and production-oriented engineering.

---

# 2. Forecasting Problem

## 2.1 Target

Let

$$
Y_t
$$

denote the average French electricity demand, measured in MW, during hour \(t\).

Raw RTE electricity-consumption observations are available at half-hour frequency.

They will be aggregated into hourly mean load:

$$
Y_t
=
\frac{Y_{t,00}+Y_{t,30}}{2}
$$

when both half-hour observations are available.

Here, hour (t) is an elapsed UTC-hour bin. The canonical table preserves the complete
expected UTC grid from 2016-01-01 00:00 inclusive through 2025-01-01 00:00 exclusive. If
either half-hour observation is unavailable, the hourly target remains null; it is not
imputed in v1.0.

The hourly `target_quality_status` is derived from both contributing RTE source statuses:
`definitive` when both are definitive, `consolidated` when both are consolidated, and `mixed`
when they disagree. Empty and partial hours are labelled `missing` and `incomplete`,
respectively. Scientific benchmarks that require final targets select
`target_quality_status == "definitive"` rather than excluding dates.

Null targets remain in the canonical timeline but are excluded from model fitting and from
MAE, RMSE, WAPE, and Bias. Missing historical load also remains explicit when later lagged or
rolling features are built; downstream code must decide whether a forecast row is usable and
must not silently interpolate the unavailable observation.

---

## 2.2 Forecast origin

Let

$$
o
$$

denote the **forecast origin**.

This is the timestamp at which the forecasting system is assumed to make its prediction.

All observational information used by the operational model must have been available at or before \(o\).

For v1.0, forecast origins occur once per elapsed UTC hour. A target row is keyed by
`origin_ts_utc`, `horizon_hours`, and `target_ts_utc`, with
`target_ts_utc = origin_ts_utc + horizon_hours`.

---

## 2.3 Forecast horizon

At each forecast origin \(o\), predict:

$$
\hat{Y}_{o+h},
\qquad
h=1,\ldots,24
$$

where \(h\) is the forecast horizon in elapsed hours.

The system therefore produces **24 forecasts from every forecast origin**.

---

# 3. Information-Availability Principle

The core methodological rule of the project is:

$$
\boxed{
\text{available\_timestamp(feature)}
\leq
\text{forecast\_origin}
}
$$

A feature may enter the operational forecasting model only if the information would genuinely have been available when the forecast was produced.

This rule applies to:

* electricity-load history;
* weather observations;
* rolling statistics;
* lagged variables;
* preprocessing;
* feature transformations;
* model tuning;
* validation.

No future target information may enter an operational feature.

---

# 4. Weather and Leakage

Weather requires special treatment.

Historical Météo-France observations describe the weather that actually occurred. They are not equivalent to meteorological forecasts that would have been available at the historical forecasting origin.

Therefore:

> **Future realized weather must not be used as an input to the operational model.**

Two separate experiments will be maintained.

## 4.1 Operational experiment

Uses only information available by the forecasting origin.

Possible weather features include:

* latest observed temperature;
* temperature mean over the previous 24 hours;
* temperature minimum over the previous 24 hours;
* temperature maximum over the previous 24 hours;
* temperature at the same hour on the previous day;
* recent temperature change;
* historical temperature climatology for the target hour.

This experiment represents the deployable forecasting system.

---

## 4.2 Weather-oracle experiment

A separate diagnostic model may use realized future weather such as:

* actual future temperature;
* actual future humidity.

This model must always be labelled:

> **ORACLE / NON-DEPLOYABLE**

Its purpose is to estimate the potential value of having accurate future-weather information.

It must never be presented as the operational forecasting performance.

---

# 5. Time Handling

All actual timestamps will be stored internally as timezone-aware UTC timestamps.

Calendar features will be computed after conversion to:

```text
Europe/Paris
```

Examples include:

* local hour;
* weekday;
* month;
* weekend;
* public holiday;
* school holiday.

The system forecasts **24 elapsed hours**, not necessarily one French civil calendar day.

This avoids ambiguity around daylight-saving transitions.

The implementation must explicitly test the March and October DST transitions.

---

# 6. Data Period

## Raw-data period

```text
2016-01-01 → 2024-12-31
```

## Modelling period

```text
2017-01-01 → 2024-12-31
```

The year 2016 is retained as warm-up history for long lags and rolling statistics.

---

# 7. Data Sources

## 7.1 RTE éCO2mix

**Role:** primary target dataset.

Use the national consolidated/definitive éCO2mix data.

Required information includes:

* timestamp;
* realized electricity consumption;
* RTE previous-day forecast where available;
* RTE same-day forecast where relevant;
* source status.

The RTE forecasts may be retained for contextual comparison.

They must **not** be used as predictors in the main forecasting models.

Otherwise the model would partly be predicting RTE consumption using RTE's own forecast.

For operational load-history features, an hourly value labelled `t` is first available at
`t + 1 hour`. The source hour uses the `:00` and `:30` measurements, while RTE's real-time
national dataset refreshes every 15 minutes. Historical backtests use the canonical
consolidated/definitive value as a documented proxy because exact historical real-time
vintages are not archived by this project.

---

## 7.2 Météo-France

**Role:** historical weather information.

Use approximately 8–12 high-coverage stations distributed across metropolitan France.

Station selection must be based on official Météo-France station metadata.

Selected stations will be documented in:

```text
configs/weather_stations.yaml
```

The v1.0 set contains Brest-Guipavas, Lille-Lesquin, Paris-Montsouris,
Strasbourg-Entzheim, Bordeaux-Mérignac, Toulouse-Blagnac, Lyon-Bron, and Marignane. Each
station has at least 99% valid hourly-temperature coverage over 2016–2024. Selection and
coverage are regenerated from the official hourly archive rather than assumed from station
name or location.

The initial national weather aggregation will use the median station temperature at every timestamp.

Météo-France temperature quality codes remain attached to station observations. Values marked
`2` (doubtful and under verification) are retained for audit but excluded from the national
median. Missing values remain explicit and are not imputed during ingestion.

The historical climatology archive supplies observation timestamps but not the historical
publication timestamp of each value. Therefore `ts_utc` must not be treated as
`available_timestamp`. The v1.0 operational contract uses a conservative 48-hour lag, so an
observation labelled `t` may enter a feature only when `t + 48 hours <= forecast_origin`.
This is an explicit project assumption based on the daily refresh of recent bulk files, not a
measured per-observation publication latency. Future realized weather remains prohibited.

Optional later improvement:

* population-weighted regional weather aggregation.

This is not required for v1.0.

---

## 7.3 Public holidays

Use official French public-holiday data.

Create features describing:

* whether the target date is a public holiday;
* holiday name where available.

The v1.0 source is the government `calendrier.api.gouv.fr` metropolitan endpoint. One
checksum-preserved JSON response is retained per local calendar year. The canonical table
stores the official label without translating or inferring it.

---

## 7.4 School holidays

Use official French school-calendar information.

Create indicators for:

* Zone A;
* Zone B;
* Zone C.

School-calendar source timestamps are offset-aware instants. Each must convert to midnight
in `Europe/Paris`; the resulting local start date is inclusive and the morning return date
is exclusive. Rows applying universally (`population = '-'`) and to pupils
(`population = 'Élèves'`) define the indicators. Teacher-only intervals do not.

The current Ministry open-data export begins at school year 2017-2018 for metropolitan
Zones A/B/C. Earlier required intervals are version-controlled transcriptions from official
Ministry/Journal Officiel calendars, whose source PDFs and checksums remain in the immutable
raw archive. The canonical source represents scheduled vacations and bridge days, not
unplanned closures.

---

## 7.5 INSEE

INSEE population data may optionally be used to construct population-weighted regional weather aggregates.

This dependency is not required for v1.0.

---

# 8. Raw Data Policy

Raw source data must be treated as immutable.

The general architecture is:

```text
official source
      ↓
downloaded source file
      ↓
data/raw/
      ↓
manifest + checksum
      ↓
schema and quality validation
      ↓
PostgreSQL
      ↓
feature-generation pipeline
      ↓
training dataset
```

Raw files must never be manually edited.

Each major download should record metadata such as:

* source;
* dataset identifier;
* download timestamp;
* requested period;
* checksum.

---

# 9. Database

PostgreSQL will contain normalized modelling data.

The database is **not** the raw-data archive.

Core tables should include:

```text
rte_load_30m
load_hourly
weather_station
weather_hourly
weather_fr_hourly
calendar_day
model_run
forecast_run
forecast_point
```

Actual timestamps should use PostgreSQL `TIMESTAMPTZ`.

`load_hourly` stores `ts_utc`, nullable `load_mw`, `observation_count`,
`target_quality_status`, and `created_at`. Its primary key is `ts_utc`; missing targets are
retained as rows with a null load and are never replaced by imputed values.

`weather_station` stores the selected official station identity and location.
`weather_hourly` preserves the complete station-by-UTC-hour grid, nullable temperature,
Météo-France temperature quality code, and source-file provenance.
`weather_fr_hourly` stores the unweighted non-doubtful station median together with reported,
usable, and doubtful station counts. Weather tables do not contain imputed values.

`calendar_day` stores one row per French civil date with the official public-holiday name and
Zone A/B/C school-holiday indicators. Its primary key is `date_local DATE`. This is a civil
label rather than an actual timestamp: hourly features convert `ts_utc` to `Europe/Paris`,
take the local date, and then join. Coverage extends through local 2025-01-01 because
2024-12-31 23:00 UTC maps to that date.

---

# 10. Feature Engineering

Feature generation should conceptually follow:

```python
build_features(
    origin_ts,
    horizon_hours,
    load_history,
    weather_history,
    calendar,
)
```

The function produces one feature row per forecast horizon.

The versioned prerequisite is `configs/forecast_contract.yaml`. It defines an hourly UTC
origin cadence, elapsed horizons 1–24, a one-hour availability lag for historical load-hour
labels, a conservative 48-hour weather-observation lag, definitive-only primary targets, and
target-timestamp fold assignment. `powercast-feature-readiness` must pass before feature
artifacts are built.

The implemented operational specification is `configs/feature_spec_v1.yaml`, documented in
`docs/feature_spec_v1.md` and built by `powercast-features build`. It produces the complete
2017–2024 `(origin_ts_utc, horizon_hours)` matrix, a resolved checksummed specification,
per-feature provenance, and a data-quality report. Predictor names are an explicit allow-list;
targets, target quality, split labels, and availability evidence remain metadata.

---

## 10.1 Horizon features

* `horizon_hours`

---

## 10.2 Calendar features

* local hour;
* weekday;
* month;
* weekend;
* public holiday;
* Zone A school holiday;
* Zone B school holiday;
* Zone C school holiday.

---

## 10.3 Cyclic features

Examples:

$$
\sin\left(\frac{2\pi\cdot hour}{24}\right)
$$

$$
\cos\left(\frac{2\pi\cdot hour}{24}\right)
$$

and equivalent day-of-year cyclic encodings.

---

## 10.4 Load-history features

Candidate features include:

* same hour previous day;
* same hour previous week;
* lag 48 hours;
* lag 336 hours;
* last observed load;
* previous 24-hour mean;
* previous 24-hour standard deviation;
* previous 7-day mean;
* last-24-hour load change;
* yesterday versus previous-week difference.

All rolling windows must be defined relative to the forecast origin.

---

## 10.5 Weather-history features

Candidate operational features include:

* latest known temperature;
* previous-24-hour temperature mean;
* previous-24-hour minimum;
* previous-24-hour maximum;
* previous-day same-hour temperature;
* recent temperature change;
* historical climatological temperature for the target hour.

---

# 11. Leakage Controls

Temporal leakage is treated as a first-class project risk.

Every observational feature should satisfy:

```python
assert feature_available_ts <= origin_ts
```

The v1 builder enforces this with row-level load, weather, and climatology cutoff timestamps and
target-relative-lag availability masks. Full load rolling windows end at `origin_ts_utc - 1
hour`; weather observations and windows end at or before `origin_ts_utc - 48 hours`. The
target-relative 24-hour load lag is unavailable at horizon 24 and remains null by construction.
No future value is substituted. Temperature climatology is frozen by target UTC year using only
sources available at that year's earliest forecast origin.

The project must explicitly guard against:

* future target values entering lagged features;
* rolling windows containing future observations;
* realized future weather in operational models;
* preprocessing fitted on validation/test data;
* 2024 influencing feature selection;
* 2024 influencing hyperparameter tuning;
* random train/test splitting;
* duplicated timestamps around DST;
* notebook-only transformations not represented in production code.

Leakage tests must be automated wherever possible.

---

# 12. Model Hierarchy

Models will be introduced progressively.

The scientific progression is:

$$
\text{Naive}
\rightarrow
\text{Seasonal baseline}
\rightarrow
\text{Ridge}
\rightarrow
\text{LightGBM}
$$

The purpose is to measure how much predictive value is added by increasing model complexity.

---

## 12.1 Previous-day baseline

$$
\hat{Y}_t = Y_{t-24}
$$

Purpose:

> Minimal persistence benchmark.

---

## 12.2 Previous-week baseline

$$
\hat{Y}_t = Y_{t-168}
$$

Purpose:

> Strong weekly-seasonality benchmark.

---

## 12.3 Blended seasonal baseline

$$
\hat{Y}_t
=
\alpha Y_{t-24}
+
(1-\alpha)Y_{t-168}
$$

where

$$
\alpha \in \{0,0.1,\ldots,1\}
$$

and \(\alpha\) is selected using validation data only.

---

## 12.4 Ridge regression

Ridge provides an interpretable regularized-linear ML baseline.

Conceptually:

$$
Y_t
=
\beta_0
+
\beta_1Y_{t-24}
+
\beta_2Y_{t-168}
+
\beta_3T_{\text{known}}
+
\gamma_{\text{hour}}
+
\delta_{\text{weekday}}
+
\eta_{\text{holiday}}
+
\epsilon_t
$$

Transformations must be fitted independently inside each training fold using a scikit-learn `Pipeline`.

---

## 12.5 LightGBM

LightGBM is the main nonlinear model.

It must use the **same operational information set** as Ridge.

LightGBM must not receive future information that is unavailable to Ridge.

---

## 12.6 Oracle LightGBM

The oracle model uses realized future weather.

Its purpose is diagnostic only.

Its results must always be clearly separated from operational model results.

---

# 13. Temporal Validation

Random splitting is prohibited.

Use expanding-window validation.

| Fold  | Training  | Validation |
| ----- | --------- | ---------- |
| A     | 2017–2020 | 2021       |
| B     | 2017–2021 | 2022       |
| C     | 2017–2022 | 2023       |
| Final | 2017–2023 | 2024       |

The 2024 test period must remain untouched during:

* feature engineering;
* model selection;
* baseline selection;
* hyperparameter tuning;
* model comparison decisions.

The final workflow is:

```text
2017–2020 → validate on 2021
2017–2021 → validate on 2022
2017–2022 → validate on 2023
              ↓
       choose specification
              ↓
       freeze hyperparameters
              ↓
       refit on 2017–2023
              ↓
        evaluate on 2024
```

A core methodological statement for the project is:

> All model and hyperparameter decisions are based on rolling historical validation, while 2024 is held out until final evaluation.

## 13.1 External post-benchmark case studies

Analyses using observations after 2024 must remain physically and methodologically separate
from the core benchmark. They may describe behavior under unusual conditions, but they must
not select features, models, validation rules, or hyperparameters. Recent sources must retain
their publication/revision status, use immutable checksum-preserved snapshots, and report the
latest complete common period instead of implying final-data completeness. The isolated 2026
extreme-heat notebook follows this policy under `case_study_2026` paths.

---

# 14. Hyperparameter Tuning

Hyperparameter tuning will be performed with Optuna.

The tuning objective will be the mean MAE across the three validation years:

$$
Objective(\theta)
=
\frac{
MAE_{2021}(\theta)
+
MAE_{2022}(\theta)
+
MAE_{2023}(\theta)
}{3}
$$

The 2024 test set must never enter the tuning objective.

Approximately 40 trials are sufficient for v1.0.

The objective is robust model selection, not exhaustive hyperparameter search.

---

# 15. Evaluation Metrics

## 15.1 Primary metric: MAE

$$
MAE
=
\frac{1}{N}
\sum_{i=1}^{N}
|y_i-\hat y_i|
$$

MAE is the primary model-selection metric.

---

## 15.2 RMSE

$$
RMSE
=
\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}
(y_i-\hat y_i)^2
}
$$

RMSE is a secondary metric and gives greater weight to large errors.

---

## 15.3 WAPE

$$
WAPE
=
\frac{
\sum_i |y_i-\hat y_i|
}{
\sum_i |y_i|
}
$$

---

## 15.4 Mean signed error

$$
Bias
=
\frac{1}{N}
\sum_{i=1}^{N}
(\hat y_i-y_i)
$$

This identifies systematic underprediction or overprediction.

---

# 16. Error Analysis

Model evaluation must go beyond a single leaderboard.

For each model, report:

| Model            | MAE | RMSE | WAPE | Bias |
| ---------------- | --: | ---: | ---: | ---: |
| Previous day     |     |      |      |      |
| Previous week    |     |      |      |      |
| Seasonal blend   |     |      |      |      |
| Ridge            |     |      |      |      |
| LightGBM         |     |      |      |      |
| Oracle LightGBM* |     |      |      |      |

* Oracle uses realized future weather and is not deployable.

---

## 16.1 Horizon analysis

Compute:

$$
MAE(h),
\qquad
h=1,\ldots,24
$$

to understand how forecasting error evolves with the prediction horizon.

---

## 16.2 Conditional error analysis

Analyse MAE by:

* local hour;
* weekday;
* weekday versus weekend;
* holiday versus normal day;
* month;
* season;
* temperature decile.

Also analyse signed error by forecast horizon.

---

## 16.3 Worst-case analysis

Inspect the 20 worst forecast origins manually.

For each case record:

* date;
* MAE;
* peak absolute error;
* weather conditions;
* holiday status;
* model bias;
* plausible explanation.

The goal is to understand **why the model fails**, not merely how often it fails.

---

# 17. Weather-Oracle Analysis

Train:

$$
M_{\text{operational}}
$$

and

$$
M_{\text{oracle}}
$$

under the same temporal validation protocol.

Compute:

$$
\Delta MAE
=
MAE_{\text{operational}}
-
MAE_{\text{oracle}}
$$

Interpretation:

> Potential value of accurate future-weather information.

Do not interpret this difference as deployable performance improvement.

---

# 18. Testing Strategy

The project will contain four main testing layers.

## Data tests

Examples:

* duplicate timestamps;
* missing timestamps;
* invalid ranges;
* incorrect hourly aggregation;
* weather-station coverage.

## Feature tests

Examples:

* lag correctness;
* rolling-window correctness;
* timestamp availability;
* DST transitions;
* operational/oracle separation.

## Model tests

Examples:

* expected prediction shape;
* reproducibility;
* valid model artifact;
* 24 forecasts returned.

## API tests

Examples:

* endpoint status codes;
* schema validation;
* invalid requests;
* correct number of forecasts.

---

# 19. Reproducibility

The project should be reproducible from a clean clone.

A new user should eventually be able to run:

```bash
git clone <repository-url>
cd french-electricity-forecast

uv sync
cp .env.example .env

docker compose up -d db

uv run python -m powercast.data.build_all

uv run python -m powercast.models.train

uv run pytest

docker compose up --build
```

The project passes its reproducibility requirement only if these documented commands reproduce the system without undocumented manual modifications.

---

# 20. Application Layer

The final v1.0 system will expose the forecasting model through a small FastAPI service.

Planned endpoints:

```text
GET  /health
GET  /model
POST /forecast
GET  /forecast/{forecast_id}
GET  /backtest/summary
```

A Streamlit dashboard will provide:

### Forecast explorer

* forecast origin;
* model;
* forecast horizon;
* actual versus predicted load;
* recent load history;
* hourly errors.

### Model performance

* leaderboard;
* MAE by horizon;
* MAE by month;
* MAE by local hour;
* bias by horizon.

### Methodology

* data sources;
* temporal split;
* feature-availability rule;
* operational versus oracle distinction;
* project limitations.

---

# 21. Technical Stack

The initial stack is intentionally limited.

| Purpose               | Technology             |
| --------------------- | ---------------------- |
| Python environment    | Python 3.12            |
| Dependency management | uv                     |
| Tables                | pandas, NumPy          |
| File storage          | PyArrow                |
| HTTP                  | httpx                  |
| Database              | PostgreSQL             |
| Database access       | SQLAlchemy, psycopg    |
| Linear modelling      | scikit-learn           |
| Main model            | LightGBM               |
| Tuning                | Optuna                 |
| Model artifacts       | joblib                 |
| API                   | FastAPI, Uvicorn       |
| Configuration         | pydantic-settings      |
| Dashboard             | Streamlit, Plotly      |
| Static figures        | Matplotlib             |
| Testing               | pytest                 |
| Code quality          | Ruff                   |
| Containers            | Docker, Docker Compose |
| CI                    | GitHub Actions         |

---

# 22. Repository Structure

Target repository structure:

```text
french-electricity-forecast/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── configs/
│   ├── project.yaml
│   ├── weather_stations.yaml
│   └── region_weights.csv
│
├── data/
│   ├── raw/
│   │   ├── rte/
│   │   ├── meteo/
│   │   └── calendar/
│   └── sample/
│
├── docs/
│   ├── methodology.md
│   ├── data_dictionary.md
│   └── decisions.md
│
├── notebooks/
│   ├── 01_data_quality.ipynb
│   ├── 02_eda.ipynb
│   └── 03_error_analysis.ipynb
│
├── reports/
│   ├── figures/
│   └── final_report.md
│
├── artifacts/
│   ├── model_v1.joblib
│   ├── feature_spec_v1.json
│   ├── metrics_v1.json
│   └── best_params_v1.json
│
├── sql/
│   └── schema.sql
│
├── src/
│   └── powercast/
│       ├── config.py
│       ├── db.py
│       ├── data/
│       ├── features/
│       ├── models/
│       ├── evaluation/
│       ├── serving/
│       ├── api/
│       └── dashboard/
│
├── tests/
│
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── compose.yaml
├── Makefile
├── pyproject.toml
├── uv.lock
├── PROJECT_SPEC.md
└── README.md
```

---

# 23. Definition of v1.0

The project reaches v1.0 when it contains:

* reproducible RTE ingestion;
* reproducible Météo-France ingestion;
* calendar ingestion;
* PostgreSQL normalized tables;
* documented data-quality checks;
* leakage-safe feature generation;
* previous-day baseline;
* previous-week baseline;
* blended seasonal baseline;
* Ridge regression;
* LightGBM;
* rolling-origin validation;
* Optuna tuning;
* untouched 2024 final evaluation;
* error analysis;
* weather-oracle experiment;
* FastAPI;
* Streamlit;
* automated tests;
* Docker Compose;
* GitHub Actions;
* reproducible clean-room execution;
* README;
* methodology report;
* final model artifacts;
* tagged `v1.0.0` release.

---

# 24. Non-Goals for v1.0

The following technologies are deliberately excluded from the first version:

* LSTM;
* Temporal Fusion Transformer;
* Transformer forecasting;
* PyTorch;
* Spark;
* Databricks;
* Azure;
* Airflow;
* Kubernetes;
* Kafka;
* RAG;
* LLM agents;
* MLflow;
* feature stores;
* microservices.

They should not be added unless a concrete limitation of v1.0 demonstrates that they are necessary.

The priority is:

> **good baselines + valid evaluation + clean code + tests + reproducibility + deployment**

rather than technological complexity.

---

# 25. Success Criteria

The project will be considered scientifically successful if:

1. all operational features respect the information-availability rule;
2. model evaluation uses temporal rather than random validation;
3. 2024 remains untouched until final evaluation;
4. model complexity is compared against strong seasonal baselines;
5. operational and oracle weather experiments remain clearly separated;
6. results include detailed error analysis rather than only aggregate metrics.

The project will be considered technically successful if:

1. raw data can be downloaded reproducibly;
2. normalized data can be rebuilt automatically;
3. feature generation does not depend on notebook state;
4. models can be retrained through documented commands;
5. tests detect major data and leakage failures;
6. the forecasting API works independently of notebooks;
7. the application runs through Docker Compose;
8. CI passes from a clean repository;
9. another user can reproduce the system using only the README.

---

# 26. Core Project Principle

Every methodological and engineering decision should preserve the following chain:

$$
\boxed{
\text{What was known at time }o
\rightarrow
\text{features}
\rightarrow
\text{forecast}
\rightarrow
\text{future observation}
\rightarrow
\text{evaluation}
}
$$

If information from the future crosses backward through this chain, the evaluation is invalid.

The forecasting model is therefore only one component of the project.

The main objective is to build a forecasting system whose **data, assumptions, validation, results and software pipeline can all be trusted and reproduced**.
# Scope note: regional release v2

The original national specification below remains the reference for the national research.
The separate regional live pilot follows `configs/regional_release_v2.yaml` and
`docs/regional_release_v2.md`: all 12 configured regions, two-hour demand availability,
equal-weight regional/year WAPE selection, expanding 2021–2023 validation, and a frozen
2024 final evaluation. Earlier one-hour regional results are not directly interchangeable
with this release. This note does not rewrite the historical national experiments.
