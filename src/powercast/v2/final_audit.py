"""Quality provenance and a prespecified sensitivity view of the same forecasts."""

import numpy as np
import pandas as pd

from powercast.data.manifest import write_json_atomic
from powercast.v2.metrics import (
    grouped_scores,
    interval_scores,
    paired_bootstrap,
    point_scores,
    primary_score,
)
from powercast.v2.protocol import protocol


def quality_audit(hourly, raw, audit, directory):
    expected = 366 * 24 * len(protocol()["regions"])
    if len(hourly) != expected or hourly.duplicated(["region_code", "target_ts_utc"]).any():
        raise ValueError("Final hourly cohort is not the complete unique regional UTC grid")
    quality = hourly[
        [
            "region_code",
            "target_ts_utc",
            "target_load_mw",
            "source_status",
            "source_cadence_minutes",
            "target_quality_status",
        ]
    ].copy()
    quality["observed"] = np.isfinite(quality.target_load_mw)
    directory.mkdir(parents=True, exist_ok=True)
    quality.to_parquet(directory / "hourly_quality.parquet", index=False)
    summary = {
        **audit,
        "expected_region_hours": expected,
        "observed_region_hours": int(quality.observed.sum()),
        "missing_region_hours": int((~quality.observed).sum()),
        "raw_status_counts": raw.nature.value_counts().to_dict(),
        "hourly_status_counts": quality.source_status.value_counts().to_dict(),
        "by_region": quality.groupby("region_code")["observed"]
        .agg(["size", "sum"])
        .reset_index()
        .to_dict("records"),
        "raw_row_count_is_not_unique_timestamp_coverage": True,
        "historical_availability": (
            "Revised observations with assumed target+2h availability; "
            "not historical retrieval vintages"
        ),
    }
    write_json_atomic(summary, directory / "data_audit.json")
    return summary


def verify_forecast_grid(rows, regions):
    keys = ["region_code", "target_ts_utc", "horizon_hours"]
    if rows.duplicated(keys).any() or sorted(rows.region_code.unique()) != sorted(regions):
        raise ValueError("Final predictions have duplicate keys or missing regions")
    groups = rows.groupby(["region_code", "horizon_hours"], observed=True)
    if len(groups) != len(regions) * 24 or not groups.size().eq(8784).all():
        raise ValueError("Final predictions omit configured targets/horizons")
    if not rows.horizon_hours.isin(range(1, 25)).all():
        raise ValueError("Unexpected forecast horizon")
    if not rows.target_ts_utc.between(
        pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC"), inclusive="left"
    ).all():
        raise ValueError("Forecast target outside 2024")
    if not rows.target_ts_utc.eq(
        rows.origin_ts_utc + pd.to_timedelta(rows.horizon_hours, unit="h")
    ).all():
        raise ValueError("Forecast origin/horizon mismatch")
    if (rows.eligible & (~rows.input_eligible | ~np.isfinite(rows.target_load_mw))).any():
        raise ValueError("Invalid evaluation eligibility")


def assessment(rows, complex_replacement=True):
    interval = paired_bootstrap(rows, "prediction_mw", "reference_mw")
    regional = grouped_scores(rows, ["region_code"]).set_index("region_code").wape_percent
    reference = (
        grouped_scores(rows, ["region_code"], "reference_mw").set_index("region_code").wape_percent
    )
    coverage = {
        str(r): interval_scores(g)["coverage"]
        for r, g in rows.groupby("region_code", observed=True)
    }
    coverage["overall"] = interval_scores(rows)["coverage"]
    gates = {
        "complete_predictions": point_scores(rows)["forecast_coverage"] == 1,
        "paired_improvement_if_complex": not complex_replacement
        or (interval["upper_pp"] is not None and interval["upper_pp"] < 0),
        "no_region_degrades_over_five_percent": bool((regional <= 1.05 * reference).all()),
        "nominal_interval_coverage": all(
            x is not None and 0.85 <= x <= 0.95 for x in coverage.values()
        ),
    }
    primary, baseline = primary_score(rows), primary_score(rows, "reference_mw")
    eligible = int(rows.eligible.sum())
    intervals = interval_scores(rows)
    return {
        "primary_wape_percent": primary if np.isfinite(primary) else None,
        "reference_wape_percent": baseline if np.isfinite(baseline) else None,
        "point_metrics": point_scores(rows),
        "reference_metrics": point_scores(rows, "reference_mw"),
        "paired_95_ci": interval,
        "interval_coverage": coverage,
        "interval_metrics": intervals,
        "interval_availability": intervals["interval_hours"] / eligible if eligible else None,
        "gates": gates,
    }


def sensitivity_report(rows, directory, complex_replacement=True):
    quality = pd.read_parquet(
        directory / "hourly_quality.parquet",
        columns=["region_code", "target_ts_utc", "source_status"],
    )
    labelled = rows.merge(
        quality, on=["region_code", "target_ts_utc"], how="left", validate="many_to_one"
    )
    if labelled.source_status.isna().any():
        raise ValueError("Missing quality provenance in final predictions")
    secondary = labelled.copy()
    secondary["eligible"] &= secondary.source_status.eq("definitive")
    primary = assessment(labelled, complex_replacement)
    sensitivity = assessment(secondary, complex_replacement)
    excluded = labelled.loc[labelled.eligible & ~secondary.eligible]
    result = {
        "primary": primary,
        "definitive_only": sensitivity,
        "excluded_forecast_instances": len(excluded),
        "excluded_region_hours": len(excluded.drop_duplicates(["region_code", "target_ts_utc"])),
        "same_predictions_no_refitting": True,
        "gate_disagreement": primary["gates"] != sensitivity["gates"],
        "interpretation": (
            "Primary cohort fixed before scoring. "
            "Sensitivity is not an alternative selection opportunity."
        ),
    }
    write_json_atomic(result, directory / "sensitivity.json")
    excluded.drop(columns=["reference_mw"], errors="ignore").to_csv(
        directory / "exception_predictions.csv", index=False
    )
    return result
