"""Development selection, immutable freeze and one protected evaluation."""

import calendar
import hashlib
import importlib.metadata
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.amendment import amendment, evaluation_identity, final_directory
from powercast.v2.data import load_final_hourly, prepare_development
from powercast.v2.estimators import fit_classical, fit_tabular, predict_classical, predict_tabular
from powercast.v2.features import build_features
from powercast.v2.metrics import (
    add_intervals,
    grouped_scores,
    interval_scores,
    paired_bootstrap,
    peak_scores,
    point_scores,
    primary_score,
)
from powercast.v2.protocol import (
    DEFAULT_PROTOCOL,
    ROOT,
    protocol,
    require_freeze,
    seal_protocol,
    stamp,
)
from powercast.v2.study import ROW_COLUMNS, cutoff_for_year, verify_feature_cache

KEYS = ["region_code", "origin_ts_utc", "target_ts_utc", "horizon_hours"]
SCIENTIFIC_MODULES = [
    "data.py",
    "features.py",
    "estimators.py",
    "metrics.py",
    "study.py",
    "evidence.py",
    "protocol.py",
    "comparison.py",
]
COMPLEXITY = {
    "weekly_naive": 0,
    "pooled_ridge": 1,
    "regional_ridge": 2,
    "classical": 3,
    "lightgbm": 4,
}


def simplicity_key(specification):
    family = specification["family"]
    detail = 0
    if family == "lightgbm":
        parameters = specification["parameters"]
        detail = parameters["n_estimators"] * parameters["num_leaves"]
    elif family == "classical":
        options = specification["options"]
        detail = sum(options["order"]) + sum(options["seasonal_order"])
    return COMPLEXITY[family], detail


def read_predictions(directory, year=None):
    paths = sorted(directory.glob(f"{year if year else '*'}_h*.parquet"))
    expected = 24 if year else 72
    if len(paths) != expected:
        raise ValueError(
            f"Incomplete forecast grid in {directory}: {len(paths)}/{expected} partitions"
        )
    pieces = []
    for path in paths:
        part = pd.read_parquet(path)
        years = part.year.unique()
        if len(years) != 1 or sorted(part.region_code.unique()) != protocol()["regions"]:
            raise ValueError("Forecast partition omits a configured year or region")
        expected_hours = (366 if calendar.isleap(int(years[0])) else 365) * 24
        if not part.groupby("region_code", observed=True).size().eq(expected_hours).all():
            raise ValueError("Forecast partition omits expected target hours")
        if "input_eligible" not in part:
            horizon = int(part.horizon_hours.iloc[0])
            inputs = pd.read_parquet(
                directory.parent.parent / "features" / f"h{horizon:02}.parquet",
                columns=KEYS + ["input_eligible"],
            )
            part = part.merge(inputs, on=KEYS, how="left", validate="one_to_one")
            if part.input_eligible.isna().any():
                raise ValueError("Cannot reconcile input eligibility against feature cache")
        pieces.append(part)
    rows = pd.concat(pieces, ignore_index=True)
    if rows.duplicated(KEYS).any():
        raise ValueError("Duplicate forecast identities")
    return rows.sort_values(KEYS).reset_index(drop=True)


def matched(left, right, name="reference_mw"):
    if not left[KEYS + ["eligible", "target_load_mw"]].equals(
        right[KEYS + ["eligible", "target_load_mw"]]
    ):
        raise ValueError("Models do not share the predeclared evaluation cohort")
    result = left.copy()
    result[name] = right.prediction_mw.to_numpy()
    return result


def diagnostics(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rows = rows.copy()
    month = rows.target_ts_utc.dt.month
    rows["season"] = month.map(
        {
            12: "winter",
            1: "winter",
            2: "winter",
            3: "spring",
            4: "spring",
            5: "spring",
            6: "summer",
            7: "summer",
            8: "summer",
            9: "autumn",
            10: "autumn",
            11: "autumn",
        }
    )
    rows["week"] = rows.target_ts_utc.dt.strftime("%G-W%V")
    for dimension in ["region_code", "horizon_hours", "year", "season", "week"]:
        grouped_scores(rows, [dimension]).to_csv(directory / f"by_{dimension}.csv", index=False)
    grouped_scores(rows, ["region_code", "year"]).to_csv(
        directory / "primary_groups.csv", index=False
    )
    peaks = peak_scores(rows)
    peaks.to_parquet(directory / "peaks.parquet", index=False)
    residuals = rows.loc[rows.eligible].assign(
        residual_mw=lambda x: x.prediction_mw - x.target_load_mw
    )
    residuals.groupby(["region_code", "horizon_hours"], observed=True).residual_mw.quantile(
        [0.01, 0.1, 0.5, 0.9, 0.99]
    ).rename("residual_mw").reset_index().rename(columns={"level_2": "quantile"}).to_csv(
        directory / "residual_quantiles.csv", index=False
    )
    autocorrelation = []
    for region, group in residuals.loc[residuals.horizon_hours.eq(1)].groupby(
        "region_code", observed=True
    ):
        series = group.set_index("target_ts_utc").residual_mw.sort_index().asfreq("h")
        for lag in [1, 24, 168]:
            autocorrelation.append(
                {
                    "region_code": region,
                    "lag_hours": lag,
                    "correlation": series.corr(series.shift(lag)),
                }
            )
    pd.DataFrame(autocorrelation).to_csv(directory / "residual_autocorrelation.csv", index=False)
    summary = {
        "primary_wape_percent": primary_score(rows) if np.isfinite(primary_score(rows)) else None,
        "aggregate": point_scores(rows),
        "forecast_instances_are_not_unique_consumption": True,
        "complete_peak_forecasts": len(peaks),
        "peak_magnitude_mae_mw": float(peaks.peak_absolute_error_mw.mean()) if len(peaks) else None,
        "peak_time_mae_hours": float(peaks.peak_time_absolute_error_hours.mean())
        if len(peaks)
        else None,
    }
    if "lower_mw" in rows:
        summary["intervals"] = interval_scores(rows)
        for dimension in ["region_code", "horizon_hours"]:
            pd.DataFrame(
                [
                    {dimension: str(k), **interval_scores(g)}
                    for k, g in rows.groupby(dimension, observed=True)
                ]
            ).to_csv(directory / f"intervals_by_{dimension}.csv", index=False)
    write_json_atomic(summary, directory / "summary.json")
    return summary


def freeze_selection(output=ROOT):
    if (output / "freeze.json").exists():
        return require_freeze(output)
    seal_protocol(output)
    verify_feature_cache(output)
    finalists = json.loads((output / "lightgbm_finalists.json").read_text())
    with sqlite3.connect(f"file:{(output / 'optuna.sqlite3').resolve()}?mode=ro", uri=True) as db:
        complete_trials = db.execute(
            "SELECT COUNT(*) FROM trials WHERE state='COMPLETE'"
        ).fetchone()[0]
    if complete_trials != 40 or len(finalists) != 3:
        raise ValueError("Freeze requires 40 completed LightGBM trials and three full finalists")
    # Reconcile each partition against canonical inputs before freezing. The streaming
    # comparison keeps the full cohort without loading every year/horizon at once.
    from powercast.v2.comparison import build_comparison

    build_comparison(output)
    review_path = output / "development_comparison.json"
    review = json.loads(review_path.read_text())
    if review["status"] != "development_complete":
        raise ValueError("Freeze requires a complete, reconciled development comparison")
    comparisons = review["comparisons"]
    eligible = [x for x in comparisons if x["eligible_for_selection"]]
    best = min(x["primary_wape_percent"] for x in eligible)
    tied = [
        x
        for x in eligible
        if x["primary_wape_percent"] <= best + protocol()["selection"]["tie_tolerance_pp"]
    ]
    chosen = min(
        tied, key=lambda x: (*simplicity_key(x["specification"]), x["primary_wape_percent"])
    )
    # Development evidence is exploratory. Final gates are applied without retuning.
    scientific = {
        str(Path(__file__).with_name(p).relative_to(Path.cwd())): sha256_file(
            Path(__file__).with_name(p)
        )
        for p in SCIENTIFIC_MODULES
    }
    for name in [
        "src/powercast/features/regional.py",
        "src/powercast/data/regional.py",
        "src/powercast/data/calendar.py",
        "src/powercast/data/manifest.py",
    ]:
        scientific[name] = sha256_file(Path(name))
    freeze = {
        "frozen_at": stamp(),
        "development_review_sha256": sha256_file(review_path),
        "protocol_sha256": sha256_file(DEFAULT_PROTOCOL),
        "scientific_code_sha256": scientific,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "statsmodels", "lightgbm", "joblib"]
        },
        "uv_lock_sha256": sha256_file(Path("uv.lock")),
        "external_inputs_sha256": {
            "artifacts/calendar/calendar_day.parquet": sha256_file(
                Path("artifacts/calendar/calendar_day.parquet")
            ),
        },
        "chosen": chosen,
        "reference": next(x for x in comparisons if x["name"] == "regional_ridge"),
        "comparisons": comparisons,
        "development_data_sha256": sha256_file(output / "development_hourly.parquet"),
        "evidence_sha256": {
            str(p.relative_to(output)): sha256_file(p)
            for p in sorted((output / "predictions").glob("*/*"))
            if p.suffix in {".parquet", ".json"}
        },
        "final_evaluation_policy": "2024 once, no retuning; failed gates retain shadow status",
    }
    write_json_atomic(freeze, output / "freeze.json")
    return freeze


def fit_specification(hourly, specification, cutoff, directory, *, progress=None):
    directory.mkdir(parents=True, exist_ok=True)
    contract = {
        "specification": specification,
        "fit_cutoff": cutoff.isoformat(),
        "hourly_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(hourly, index=True).to_numpy().tobytes()
        ).hexdigest(),
        "schema": {name: str(dtype) for name, dtype in hourly.dtypes.items()},
    }
    contract_path = directory / "training_contract.json"
    if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
        raise ValueError("Training checkpoint differs from specification, cutoff or input data")
    write_json_atomic(contract, contract_path)
    checkpoints = directory / "fits"
    checkpoints.mkdir(exist_ok=True)

    def fit_or_resume(key, train):
        path = checkpoints / f"{key}.joblib"
        metadata_path = path.with_suffix(".json")
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if sha256_file(path) != metadata["sha256"]:
                raise ValueError(f"Training checkpoint failed checksum: {path.name}")
            fitted, audit = joblib.load(path)
        else:
            fitted, audit = train()
            temporary = path.with_suffix(".part")
            joblib.dump((fitted, audit), temporary, compress=3)
            temporary.replace(path)
            write_json_atomic({"sha256": sha256_file(path)}, metadata_path)
        models[key] = fitted
        audits.append(audit)
        status = {
            "updated_at": stamp(),
            "completed_fits": len(models),
            "total_fits": total,
            "fit": str(key),
            "fit_cutoff": cutoff.isoformat(),
        }
        write_json_atomic(status, directory / "training_status.json")
        if progress:
            progress(completed_fits=len(models), total_fits=total, fit=str(key))

    models, audits = {}, []
    total = hourly.region_code.nunique() if specification["family"] == "classical" else 24
    if specification["family"] == "classical":
        for region, group in hourly.groupby("region_code", observed=True):

            def train_classical(group=group, region=region):
                model = fit_classical(
                    group.set_index("target_ts_utc").target_load_mw,
                    cutoff,
                    specification["options"],
                )
                return model, {"region": region, **model["audit"]}

            fit_or_resume(region, train_classical)
    elif specification["family"] != "weekly_naive":
        for h in range(1, 25):

            def train_tabular(h=h):
                frame = build_features(hourly, h)
                training = frame.loc[
                    frame.eligible & (frame.target_ts_utc + pd.Timedelta(hours=2)).le(cutoff)
                ]
                model = fit_tabular(training, specification)
                return model, {
                    "horizon": h,
                    "latest_label": training.target_ts_utc.max().isoformat(),
                    "latest_label_available": (
                        training.target_ts_utc.max() + pd.Timedelta(hours=2)
                    ).isoformat(),
                    "training_rows": len(training),
                }

            fit_or_resume(h, train_tabular)
    package = {
        "specification": specification,
        "models": models,
        "audits": audits,
        "fit_cutoff": cutoff.isoformat(),
    }
    temporary = directory / "models.joblib.part"
    joblib.dump(package, temporary, compress=3)
    temporary.replace(directory / "models.joblib")
    return package


def predict_package(package, hourly, *, year=None, feature_rows=None):
    pieces = []
    classical = {}
    if package["specification"]["family"] == "classical":
        origins = (
            pd.DatetimeIndex(feature_rows.origin_ts_utc.unique())
            if feature_rows is not None
            else pd.date_range(
                pd.Timestamp(f"{year}-01-01", tz="UTC") - pd.Timedelta(hours=24),
                pd.Timestamp(f"{year + 1}-01-01", tz="UTC") - pd.Timedelta(hours=2),
                freq="h",
            )
        )
        for region, model in package["models"].items():
            series = (
                hourly.loc[hourly.region_code.eq(region)].set_index("target_ts_utc").target_load_mw
            )
            classical[region] = (origins, predict_classical(model, series, origins))
    for h in range(1, 25):
        frame = (
            build_features(hourly, h)
            if feature_rows is None
            else feature_rows.loc[feature_rows.horizon_hours.eq(h)]
        )
        if year is not None:
            frame = frame.loc[frame.year.eq(year)]
        rows = frame[ROW_COLUMNS].copy()
        family = package["specification"]["family"]
        if family == "weekly_naive":
            rows["prediction_mw"] = frame.load_target_lag_168h_mw
        elif family == "classical":
            rows["prediction_mw"] = np.nan
            for region, (origins, prediction) in classical.items():
                mask = rows.region_code.eq(region)
                rows.loc[mask, "prediction_mw"] = prediction[
                    origins.get_indexer(rows.loc[mask, "origin_ts_utc"]), h - 1
                ]
        else:
            rows["prediction_mw"] = predict_tabular(package["models"][h], frame)
        pieces.append(rows)
    return pd.concat(pieces, ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def final_evaluation(output=ROOT):
    from powercast.v2.recovery import study_owner

    with study_owner(output) as progress:
        progress(stage="final_2024_preflight")
        return _final_evaluation(output, progress)


def _final_evaluation(output, progress):
    frozen = require_freeze(output)
    destination = final_directory(output)
    identity = evaluation_identity(output)
    if (destination / "decision.json").exists():
        decision = json.loads((destination / "decision.json").read_text())
        if (
            sha256_file(destination / "chosen/predictions.parquet")
            != decision["predictions_sha256"]
        ):
            raise ValueError("Completed final predictions changed")
        if decision.get("reference_predictions_sha256") and (
            sha256_file(destination / "reference/predictions.parquet")
            != decision["reference_predictions_sha256"]
        ):
            raise ValueError("Completed reference predictions changed")
        if decision["freeze_sha256"] != sha256_file(output / "freeze.json"):
            raise ValueError("Completed final decision belongs to another freeze")
        if decision.get("evaluation_id", identity) != identity:
            raise ValueError("Completed decision belongs to another evaluation")
        for name in ["sensitivity", "data_audit"]:
            expected = decision.get(f"{name}_sha256")
            if expected and sha256_file(destination / f"{name}.json") != expected:
                raise ValueError(f"Completed final {name} changed")
        return decision
    destination.mkdir(exist_ok=True)
    # A restart resumes the same frozen specifications; completed predictions are immutable.
    hourly, audit = load_final_hourly(output)
    history = prepare_development(output)
    access = {"opened_at": stamp(), "freeze_sha256": sha256_file(output / "freeze.json"), **audit}
    if not (destination / "access.json").exists():
        write_json_atomic(access, destination / "access.json")
    with (destination / "access_history.jsonl").open("a") as stream:
        stream.write(json.dumps(access) + "\n")
    evaluated = {}
    for role in ["chosen", "reference"]:
        item = frozen[role]
        progress(
            stage="final_2024_training",
            candidate=item["name"],
            role=role,
            completed_fits=0,
            total_fits=24,
        )
        directory = destination / role
        directory.mkdir(exist_ok=True)
        path = directory / "predictions.parquet"
        prediction_contract = {
            "freeze_sha256": sha256_file(output / "freeze.json"),
            "source_sha256": audit["source_sha256"],
            "evaluation_id": identity,
        }
        metadata_path = directory / "predictions.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if metadata != {**prediction_contract, "sha256": sha256_file(path)}:
                raise ValueError("Final prediction checkpoint failed integrity check")
            evaluated[role] = pd.read_parquet(path)
            diagnostics(evaluated[role], directory)
            continue
        package = fit_specification(
            history, item["specification"], cutoff_for_year(2024), directory, progress=progress
        )
        progress(stage="final_2024_predictions", role=role)
        rows = predict_package(package, hourly, year=2024)
        if amendment(output):
            from powercast.v2.final_audit import verify_forecast_grid

            verify_forecast_grid(rows, protocol()["regions"])
        seed = read_predictions(output / "predictions" / item["name"], 2023)
        seed = seed.loc[seed.target_ts_utc.ge("2023-09-30")]
        rows = add_intervals(rows, seed)
        temporary = path.with_suffix(".part")
        rows.to_parquet(temporary, index=False)
        temporary.replace(path)
        write_json_atomic({**prediction_contract, "sha256": sha256_file(path)}, metadata_path)
        progress(stage="final_2024_diagnostics", role=role)
        diagnostics(rows, directory)
        evaluated[role] = rows
    progress(stage="final_2024_release_gates")
    rows = matched(evaluated["chosen"], evaluated["reference"])
    interval = paired_bootstrap(rows, "prediction_mw", "reference_mw")
    regional = grouped_scores(rows, ["region_code"]).set_index("region_code").wape_percent
    baseline = (
        grouped_scores(rows, ["region_code"], "reference_mw").set_index("region_code").wape_percent
    )
    coverage = {
        str(r): interval_scores(g)["coverage"]
        for r, g in rows.groupby("region_code", observed=True)
    }
    coverage["overall"] = interval_scores(rows)["coverage"]
    complex_replacement = (
        COMPLEXITY[frozen["chosen"]["specification"]["family"]] > COMPLEXITY["regional_ridge"]
    )
    gates = {
        "complete_predictions": point_scores(rows)["forecast_coverage"] == 1,
        "paired_improvement_if_complex": not complex_replacement
        or (interval["upper_pp"] is not None and interval["upper_pp"] < 0),
        "no_region_degrades_over_five_percent": bool((regional <= 1.05 * baseline).all()),
        "nominal_interval_coverage": all(
            x is not None and 0.85 <= x <= 0.95 for x in coverage.values()
        ),
    }
    primary = primary_score(rows)
    reference_primary = primary_score(rows, "reference_mw")
    decision = {
        "evaluated_at": stamp(),
        "selected": frozen["chosen"]["name"],
        "primary_wape_percent": primary if np.isfinite(primary) else None,
        "reference_wape_percent": reference_primary if np.isfinite(reference_primary) else None,
        "paired_95_ci": interval,
        "interval_coverage": coverage,
        "gates": gates,
        "status": "validated_shadow" if all(gates.values()) else "experimental_shadow",
        "automatic_promotion": False,
        "retuning_on_2024": False,
        "freeze_sha256": sha256_file(output / "freeze.json"),
        "predictions_sha256": sha256_file(destination / "chosen/predictions.parquet"),
        "reference_predictions_sha256": sha256_file(destination / "reference/predictions.parquet"),
        "evaluation_id": identity,
    }
    if amendment(output):
        from powercast.v2.final_audit import sensitivity_report

        sensitivity = sensitivity_report(rows, destination, complex_replacement)
        decision["sensitivity"] = sensitivity
        decision["sensitivity_sha256"] = sha256_file(destination / "sensitivity.json")
        decision["data_audit_sha256"] = sha256_file(destination / "data_audit.json")
        decision["sensitivity_hold"] = sensitivity["gate_disagreement"]
        if decision["sensitivity_hold"]:
            decision["status"] = "experimental_shadow"
    write_json_atomic(decision, destination / "decision.json")
    return decision
