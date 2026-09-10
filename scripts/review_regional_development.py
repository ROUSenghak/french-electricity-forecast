"""Reconcile saved development summaries before the protected evaluation."""

import json

import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.amendment import final_directory
from powercast.v2.protocol import REPORTS, ROOT, protocol, stamp


def main():
    directory = REPORTS / "development_comparison"
    document = json.loads((directory / "comparison.json").read_text())
    if document["status"] != "development_complete" or document["failures"]:
        raise ValueError("Development evidence is incomplete")
    groups = pd.read_csv(directory / "primary_groups.csv", dtype={"region_code": str})
    checks = []
    for item in document["comparisons"]:
        rows = groups.loc[groups.name.eq(item["name"])]
        if len(rows) != 36 or rows.duplicated(["region_code", "year"]).any():
            raise ValueError("Expected 12 regions by three development years")
        if set(rows.year) != {2021, 2022, 2023}:
            raise ValueError("Review may only use development years")
        score = float(rows.wape_percent.mean())
        np.testing.assert_allclose(score, item["primary_wape_percent"], rtol=1e-12)
        checks.append({"name": item["name"], "primary_wape_percent": score})
    selected = next(
        c for c in document["comparisons"] if c["name"] == document["provisional_selected"]
    )
    best = min(checks, key=lambda x: x["primary_wape_percent"])
    bands = pd.read_csv(directory / "intervals.csv", dtype={"region_code": str})
    bands["covered_instances"] = bands.coverage * bands.interval_hours
    intervals = []
    for region, rows in bands.groupby("region_code"):
        intervals.append(
            {
                "region_code": region,
                "coverage": float(rows.covered_instances.sum() / rows.interval_hours.sum()),
                "availability": float(rows.interval_hours.sum() / rows.eligible.sum()),
            }
        )
    overview = {
        "reviewed_at": stamp(),
        "assessment": "Share with caveats",
        "scope": document["scope"],
        "selected": selected,
        "lowest_error": best,
        "primary_reconciliation": checks,
        "development_intervals": intervals,
        "horizons_outside_nominal_range": bands.loc[
            ~bands.coverage.between(0.85, 0.95), ["region_code", "horizon_hours", "coverage"]
        ].to_dict("records"),
        "source_sha256": {
            p.name: sha256_file(p)
            for p in [
                directory / "comparison.json",
                directory / "primary_groups.csv",
                directory / "intervals.csv",
            ]
        },
        "protected_evaluation_started": any(
            p.exists()
            for p in [
                final_directory(ROOT) / "access.json",
                ROOT / "final_2024/access_history.jsonl",
            ]
        ),
        "next_step": (
            "Use current_status.json/index.html for amended evaluation "
            "and pilot progress; do not repeat tuning"
        ),
    }
    write_json_atomic(overview, REPORTS / "development_review.json")
    text = f"""# Development review before final evaluation

Reviewed: {overview["reviewed_at"]}. Assessment: **Share with caveats**.

The 40-trial search and all 216 finalist fits are complete. The comparison reconciles
predictions to canonical cohorts. Independent aggregation of its region/year CSV reproduces
all {len(checks)} primary scores. The selection rule remains the declared
{protocol()["selection"]["tie_tolerance_pp"]} percentage-point simplicity tolerance.

Lowest error: {best["name"]}, {best["primary_wape_percent"]:.6f}% WAPE.
Development selection: **{selected["name"]}**, {selected["primary_wape_percent"]:.6f}% WAPE.
Its MAE is {selected["mae_mw"]:.3f} MW, RMSE {selected["rmse_mw"]:.3f} MW,
and signed bias {selected["bias_mw"]:.3f} MW. Forecast coverage on eligible inputs is
{selected["forecast_coverage"]:.2%}. The paired development comparison against regional Ridge
is {selected["paired_95_ci"]["lower_pp"]:.4f} to
{selected["paired_95_ci"]["upper_pp"]:.4f} WAPE percentage points (candidate minus Ridge).

## Interpretation and limits

These comparisons are exploratory after tuning. Simplicity is measured by trees × maximum
leaves, not a measured serving benchmark. No claim of equivalence between finalists follows.
Regional, horizon, season, weekly, residual and interval evidence is in the interactive report.
Interval coverage and availability are distinct; the warm-up period has no invented residuals.
Development coverage is not a passed final gate. Historical labels are definitive measurements,
not a reconstruction of historical retrieval times. Live revisions and gaps remain relevant.

## Verification and transition

The final loader now retains history from 2023-12-23 23:00 UTC: 24 hours of maximum horizon
plus the 169-hour origin lookback. The previous midnight cutoff would omit the first +24-hour
forecast's required rolling input. A synthetic boundary test verifies feature parity at all
24 horizons. Development features, training results and selection are unchanged.

Final training saves checksummed per-horizon fits bound to the input data, specification and
cutoff. Tests interrupt and resume training, reject altered inputs/checkpoints and detect
changed final reference predictions. The freeze also binds calendar input and dependency lock.

The original freeze is preserved. Follow [current execution evidence](index.html) for the
amended 2024 evaluation and its recorded release gates. A gate failure keeps the
model experimental/shadow; it never permits tuning against 2024. Deployment and seven actual
days of pilot evidence are separate milestones.

## Learning exercise

What changed: a reviewed, reproducible transition from development to final testing.
Why: the selection decision must precede access to the final test targets.
How verified: canonical cohort reconciliation, independent summary aggregation, boundary,
checkpoint, leakage, integrity and orchestration tests (see verification/final_transition).
Exercise: derive why the first +24-hour target at January 1 00:00 needs demand starting at
December 23 23:00. Then explain why its actual cannot enter calibration at forecast time.
"""
    (REPORTS / "development_review.md").write_text(text)
    print(
        json.dumps({"selected": selected["name"], "review": str(REPORTS / "development_review.md")})
    )


if __name__ == "__main__":
    main()
