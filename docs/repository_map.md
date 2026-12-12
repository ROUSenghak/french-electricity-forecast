# Repository map and evidence ownership

| Location | Classification | Purpose |
| --- | --- | --- |
| `src/powercast/v2/` | Current regional scientific and operational implementation | Frozen methodology, releases, source ingestion, worker and storage |
| `src/powercast/dashboard/app.py` | Current product interface | Forecast, Historical analysis, Model comparison, About, System status |
| `src/powercast/api/` | Current API | Live forecasts, retrospective benchmark, health; older replay/experiment/evidence endpoints |
| `src/powercast/serving/` | Retained historical baseline and assets | Ridge replay bundle and original experiment explorer |
| `src/powercast/data/`, `features/`, `models/`, `evaluation/` | Reused foundations and historical research | Follow regional v2 imports before changing shared logic |
| `configs/regional_release_v2.yaml` | Current regional scientific contract | Two-hour allowance, validation, metrics and gates |
| `PROJECT_SPEC.md` | Original national specification | Background; not a substitute for the regional protocol |
| `notebooks/` | Research and teaching | Dated exploratory analyses; not live execution state |
| `src/powercast/models/chronos2.py`, `scripts/run_chronos2_benchmark.py`, `artifacts/chronos2/` | Research challenger | Zero-shot Chronos-2 under the v2 contract; optional overlay dependency, not a release |
| `data/raw/` | Immutable generated/downloaded sources | Preserve bytes, sidecars and revisions |
| `data/sample/` | Committed demonstration data | Unchanged 1 h and 24 h rows of the Chronos-2 benchmark output |
| `artifacts/regional_release_v2/` | Generated scientific evidence | Original freeze, amendments, final predictions, trials and decisions |
| `reports/regional_release_v2/` | Generated presentation/evidence | Status, final report, historical charts and verification records |
| `docs/academic/`, `docs/datasets/archive/`, `output/` | Dated documents/exports | Check snapshot date and accompanying README before citing |
| `docs/archive/` | Archived narrative | Original baseline behavior and commands |
| Runtime outside repository | Operational state | Active registry, observation vintages, forecasts, evaluations and backups |
| `tests/`, `.github/workflows/ci.yml` | Verification source | Executed results still require run evidence |

Do not delete files merely because they look old. Scientific code and artifacts may be bound by
checksums, and old inputs are needed for reproducibility.

Current documentation starts at [the application guide](control_tower.md), with
[the regional protocol guide](regional_release_v2.md) and
[the Chronos-2 benchmark](chronos2_benchmark.md). Generated outputs are generally
Git-ignored; a fresh checkout must provision the documented artifacts and runtime explicitly.
