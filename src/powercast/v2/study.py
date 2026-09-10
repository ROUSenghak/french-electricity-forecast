"""Resumable, explicitly bounded development study. This module never opens 2024."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.data import prepare_development
from powercast.v2.estimators import fit_classical, fit_tabular, predict_classical, predict_tabular
from powercast.v2.features import build_features
from powercast.v2.metrics import primary_score
from powercast.v2.protocol import ROOT, protocol, seal_protocol, stamp

ROW_COLUMNS = [
    "region_code",
    "origin_ts_utc",
    "target_ts_utc",
    "horizon_hours",
    "year",
    "target_load_mw",
    "input_eligible",
    "eligible",
]


def cutoff_for_year(year):
    return pd.Timestamp(f"{year}-01-01", tz="UTC") - pd.Timedelta(hours=24)


def training_rows(frame, year):
    cutoff = cutoff_for_year(year)
    return frame.loc[frame.eligible & (frame.target_ts_utc + pd.Timedelta(hours=2)).le(cutoff)]


def verify_feature_cache(output=ROOT):
    directory = output / "features"
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["feature_code_sha256"] != sha256_file(Path(__file__).with_name("features.py")):
        raise ValueError("Feature cache differs from the current feature implementation")
    if manifest["hourly_sha256"] != sha256_file(output / "development_hourly.parquet"):
        raise ValueError("Feature cache differs from the development data")
    expected = {f"h{h:02}.parquet" for h in range(1, 25)}
    if set(manifest["files"]) != expected:
        raise ValueError("Feature manifest must cover all 24 horizons")
    for name, digest in manifest["files"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Feature cache failed checksum: {name}")


def prepare_features(output=ROOT):
    frame = prepare_development(output)
    directory = output / "features"
    directory.mkdir(exist_ok=True)
    fingerprint = sha256_file(Path(__file__).with_name("features.py"))
    manifest = directory / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text())["feature_code_sha256"] != fingerprint:
            raise ValueError("Feature implementation changed; create a new feature cache")
    for h in range(1, 25):
        path = directory / f"h{h:02}.parquet"
        if not path.exists():
            rows = build_features(frame, h)
            rows.to_parquet(path, index=False)
            print(f"Prepared horizon {h}", flush=True)
    write_json_atomic(
        {
            "feature_code_sha256": fingerprint,
            "hourly_sha256": sha256_file(output / "development_hourly.parquet"),
            "files": {p.name: sha256_file(p) for p in directory.glob("*.parquet")},
        },
        manifest,
    )


def evaluate_spec(
    specification, horizons, *, output=ROOT, save_as=None, checkpoint_directory=None, progress=None
):
    results, audits = [], []
    directory = checkpoint_directory or (output / "predictions" / save_as if save_as else None)
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        spec_path = directory / "specification.json"
        if spec_path.exists() and json.loads(spec_path.read_text()) != specification:
            raise ValueError("Cannot resume predictions with a different specification")
        if not spec_path.exists():
            write_json_atomic(specification, spec_path)
    for horizon in horizons:
        path = output / "features" / f"h{horizon:02}.parquet"
        frame = pd.read_parquet(path)
        for year in protocol()["development"]["validation_years"]:
            if progress:
                progress(horizon=horizon, validation_year=year, completed_fits=len(audits))
            valid = frame.loc[frame.year.eq(year)].copy()
            training = training_rows(frame, year)
            checkpoint = directory / f"{year}_h{horizon:02}.parquet" if directory else None
            if checkpoint and checkpoint.exists():
                saved = pd.read_parquet(checkpoint)
                if (
                    not saved[ROW_COLUMNS]
                    .reset_index(drop=True)
                    .equals(valid[ROW_COLUMNS].reset_index(drop=True))
                ):
                    raise ValueError("Checkpoint differs from the eligible feature cohort")
                prediction = saved.prediction_mw.to_numpy()
            elif specification["family"] == "weekly_naive":
                prediction = valid.load_target_lag_168h_mw.to_numpy()
            else:
                fitted = fit_tabular(training, specification)
                prediction = predict_tabular(fitted, valid)
            rows = valid[ROW_COLUMNS].copy()
            rows["prediction_mw"] = prediction
            results.append(rows)
            audits.append(
                {
                    "horizon": horizon,
                    "year": year,
                    "fit_cutoff": cutoff_for_year(year).isoformat(),
                    "latest_label": training.target_ts_utc.max().isoformat(),
                    "latest_label_available": (
                        training.target_ts_utc.max() + pd.Timedelta(hours=2)
                    ).isoformat(),
                    "training_rows": len(training),
                }
            )
            if directory:
                if not checkpoint.exists():
                    temporary = checkpoint.with_suffix(".parquet.part")
                    rows.to_parquet(temporary, index=False)
                    temporary.replace(checkpoint)
    combined = pd.concat(results, ignore_index=True)
    if directory:
        write_json_atomic(
            {
                "specification": specification,
                "audits": audits,
                "primary_wape": primary_score(combined),
                "completed_at": stamp(),
            },
            directory / "manifest.json",
        )
    return primary_score(combined)


def tune_lightgbm(output=ROOT, *, recover_interrupted=False):
    from powercast.v2.recovery import study_owner

    if (output / "freeze.json").exists():
        raise ValueError("Cannot modify the study after method freeze")
    with study_owner(output) as progress:
        return _tune_lightgbm(output, progress, recover_interrupted=recover_interrupted)


def _tune_lightgbm(output, progress, *, recover_interrupted):
    import joblib
    import optuna

    from powercast.v2.recovery import recover_trials

    seal_protocol(output)
    verify_feature_cache(output)
    config = protocol()["models"]["lightgbm"]
    sampler_path = output / "lightgbm_sampler.joblib"
    sampler = optuna.samplers.TPESampler(seed=protocol()["seed"])
    if sampler_path.exists():
        metadata = json.loads(sampler_path.with_suffix(".json").read_text())
        if metadata["sha256"] != sha256_file(sampler_path):
            raise ValueError("Sampler checkpoint failed checksum")
        if metadata["optuna_version"] != optuna.__version__:
            raise ValueError("Sampler checkpoint uses another Optuna version")
        sampler = joblib.load(sampler_path)
    study = optuna.create_study(
        study_name="lightgbm_two_hour_v2",
        direction="minimize",
        storage=f"sqlite:///{(output / 'optuna.sqlite3').resolve()}",
        load_if_exists=True,
        sampler=sampler,
    )
    if study.trials and not sampler_path.exists():
        write_json_atomic(
            {
                "at": stamp(),
                "prior_trials": len(study.trials),
                "limitation": "Legacy sampler RNG state was not saved. Continuation starts from "
                "the declared seed with recorded trial history; it is not claimed identical to "
                "an uninterrupted search. Subsequent sampler states are checkpointed.",
            },
            output / "sampler_continuation.json",
        )
    recovered = recover_trials(study, output, recover_interrupted=recover_interrupted)

    def checkpoint_sampler():
        temporary = sampler_path.with_suffix(".joblib.part")
        joblib.dump(study.sampler, temporary)
        temporary.replace(sampler_path)
        write_json_atomic(
            {
                "sha256": sha256_file(sampler_path),
                "optuna_version": optuna.__version__,
                "at": stamp(),
            },
            sampler_path.with_suffix(".json"),
        )

    def export_progress():
        completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        temporary = output / "lightgbm_trials.csv.part"
        study.trials_dataframe().to_csv(temporary, index=False)
        temporary.replace(output / "lightgbm_trials.csv")
        progress(
            completed_trials=completed, required_trials=config["trials"], recovered_trials=recovered
        )

    export_progress()

    def objective(trial):
        parameters = {
            "learning_rate": trial.suggest_float(
                "learning_rate", *config["learning_rate"], log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", *config["num_leaves"]),
            "n_estimators": trial.suggest_int("n_estimators", *config["n_estimators"]),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", *config["min_child_samples"]
            ),
            "reg_lambda": trial.suggest_float("reg_lambda", *config["reg_lambda"]),
        }
        checkpoint_sampler()
        export_progress()
        progress(
            stage="screening",
            trial=trial.number,
            parameters=parameters,
            total_fits=len(config["screening_horizons"]) * 3,
        )
        key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:20]
        return evaluate_spec(
            {"family": "lightgbm", "parameters": parameters},
            config["screening_horizons"],
            output=output,
            checkpoint_directory=output / "screening" / key,
            progress=progress,
        )

    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    # One trial at a time, two estimator threads: reproducible and below the two-fit cap.
    if completed > config["trials"]:
        raise ValueError("Study exceeds the declared completed-trial budget")

    def finished(study, trial):
        checkpoint_sampler()
        export_progress()

    if completed < config["trials"]:
        study.optimize(
            objective, n_trials=config["trials"] - completed, n_jobs=1, callbacks=[finished]
        )
    candidates = sorted(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value,
    )[: config["finalists"]]
    values = [
        {
            "name": f"lightgbm_trial_{t.number}",
            "specification": {"family": "lightgbm", "parameters": t.params},
            "screening_wape": t.value,
        }
        for t in candidates
    ]
    write_json_atomic(values, output / "lightgbm_finalists.json")
    study.trials_dataframe().to_csv(output / "lightgbm_trials.csv", index=False)
    return values


def tune_ridge(output=ROOT):
    path = output / "ridge_finalists.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, winners = [], []
    ledger = output / "ridge_trials.json"
    if ledger.exists():
        rows = json.loads(ledger.read_text())
    for family in ["pooled_ridge", "regional_ridge"]:
        for alpha in protocol()["models"]["ridge_alphas"]:
            if any(r["family"] == family and r["alpha"] == alpha for r in rows):
                continue
            spec = {"family": family, "alpha": alpha}
            value = evaluate_spec(spec, [1, 4, 12, 24], output=output)
            rows.append({**spec, "screening_wape": value})
            write_json_atomic(rows, ledger)
            print(f"Ridge screening {family} alpha={alpha}: {value:.5f}", flush=True)
        family_rows = [r for r in rows if r["family"] == family]
        best = min(r["screening_wape"] for r in family_rows)
        winner = max(
            [r for r in family_rows if r["screening_wape"] <= best + 0.01], key=lambda r: r["alpha"]
        )
        winners.append(
            {
                "name": family,
                "specification": {"family": family, "alpha": winner["alpha"]},
                "screening_wape": winner["screening_wape"],
            }
        )
    write_json_atomic(winners, path)
    return winners


def classical_benchmark(output=ROOT):
    import joblib

    hourly = prepare_development(output)
    for name, options in protocol()["models"]["classical"].items():
        directory = output / "predictions" / name
        if (directory / "manifest.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        audit, full = [], []
        for year in [2021, 2022, 2023]:
            forecasts = {}
            for region, group in hourly.groupby("region_code", observed=True):
                cache = output / "classical_cache" / f"{name}_{year}_{region}.joblib"
                cache.parent.mkdir(exist_ok=True)
                series = group.set_index("target_ts_utc").target_load_mw
                origins = pd.date_range(
                    pd.Timestamp(f"{year}-01-01", tz="UTC") - pd.Timedelta(hours=24),
                    pd.Timestamp(f"{year + 1}-01-01", tz="UTC") - pd.Timedelta(hours=2),
                    freq="h",
                )
                try:
                    fitted = (
                        joblib.load(cache)
                        if cache.exists()
                        else fit_classical(series, cutoff_for_year(year), options)
                    )
                    if not cache.exists():
                        joblib.dump(fitted, cache)
                    forecasts[region] = (origins, predict_classical(fitted, series, origins))
                    audit.append({"year": year, "region": region, **fitted["audit"]})
                except (ValueError, np.linalg.LinAlgError) as exc:
                    forecasts[region] = (origins, np.full((len(origins), 24), np.nan))
                    audit.append(
                        {"year": year, "region": region, "failed": True, "error": str(exc)}
                    )
                    print(f"Classical failure {name} {year} {region}: {exc}", flush=True)
                print(f"Classical {name} {year} {region}", flush=True)
            for horizon in range(1, 25):
                frame = pd.read_parquet(
                    output / "features" / f"h{horizon:02}.parquet", columns=ROW_COLUMNS
                )
                rows = frame.loc[frame.year.eq(year)].copy()
                rows["prediction_mw"] = np.nan
                for region, (origins, forecast) in forecasts.items():
                    mask = rows.region_code.eq(region)
                    positions = origins.get_indexer(
                        pd.DatetimeIndex(rows.loc[mask, "origin_ts_utc"])
                    )
                    if (positions < 0).any():
                        raise ValueError("Classical forecast grid does not cover targets")
                    rows.loc[mask, "prediction_mw"] = forecast[positions, horizon - 1]
                rows.to_parquet(directory / f"{year}_h{horizon:02}.parquet", index=False)
                full.append(rows)
        score = primary_score(pd.concat(full, ignore_index=True))
        write_json_atomic(
            {
                "specification": {"family": "classical", "name": name, "options": options},
                "audits": audit,
                "primary_wape": score if np.isfinite(score) else None,
                "eligible_for_selection": bool(np.isfinite(score)),
            },
            directory / "manifest.json",
        )


def complete_tabular(output=ROOT):
    from powercast.v2.recovery import study_owner

    with study_owner(output) as progress:
        verify_feature_cache(output)
        return _complete_tabular(output, progress)


def _complete_tabular(output, progress):
    candidates = [
        {"name": "weekly_naive", "specification": {"family": "weekly_naive"}},
        *json.loads((output / "ridge_finalists.json").read_text()),
        *json.loads((output / "lightgbm_finalists.json").read_text()),
    ]
    for candidate in candidates:
        if not (output / "predictions" / candidate["name"] / "manifest.json").exists():
            progress(
                stage="full_horizon_evaluation",
                candidate=candidate["name"],
                total_fits=24 * len(protocol()["development"]["validation_years"]),
            )
            value = evaluate_spec(
                candidate["specification"],
                range(1, 25),
                output=output,
                save_as=candidate["name"],
                progress=progress,
            )
            print(f"Completed {candidate['name']}: {value:.5f}", flush=True)
