"""Verified release packages and atomic activation/rollback on a single host."""

import importlib.metadata
import importlib.util
import json
import os
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.amendment import NAME, final_directory
from powercast.v2.evidence import fit_specification, predict_package
from powercast.v2.features import FEATURES, build_features, origin_features
from powercast.v2.metrics import add_intervals
from powercast.v2.protocol import ROOT, protocol, require_freeze, stamp
from powercast.v2.runtime import identity, runtime_path


def verify_release(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["release_id"] != identity({k: v for k, v in manifest.items() if k != "release_id"}):
        raise ValueError("Release manifest identity mismatch")
    for name, digest in manifest["files"].items():
        if sha256_file(directory / name) != digest:
            raise ValueError(f"Release artifact failed checksum: {name}")
    if manifest["load_availability_hours"] != 2 or manifest["horizons"] != list(range(1, 25)):
        raise ValueError("Unsupported serving contract")
    for library, version in manifest["dependencies"].items():
        if importlib.metadata.version(library) != version:
            raise ValueError(f"Serving dependency mismatch: {library}")
    for module, digest in manifest.get("serving_code_sha256", {}).items():
        if sha256_file(Path(importlib.util.find_spec(module).origin)) != digest:
            raise ValueError(f"Serving implementation mismatch: {module}")
    return manifest


def active_release(root=None):
    root = root or runtime_path()
    pointer = json.loads((root / "registry/active.json").read_text())
    directory = root / "registry/releases" / pointer["release_id"]
    manifest = verify_release(directory)
    return directory, manifest


def activate(release_id, root=None):
    import fcntl

    root = root or runtime_path()
    registry = root / "registry"
    directory = registry / "releases" / release_id
    manifest = verify_release(directory)
    with (registry / "activation.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        pointer = registry / "active.json"
        previous = json.loads(pointer.read_text())["release_id"] if pointer.exists() else None
        if previous == release_id:
            return json.loads(pointer.read_text())
        value = {
            "release_id": release_id,
            "previous_release_id": previous,
            "activated_at": stamp(),
            "mode": manifest["status"],
        }
        write_json_atomic(value, pointer)
        with (registry / "activation_history.jsonl").open("a") as log:
            log.write(json.dumps(value) + "\n")
            log.flush()
            os.fsync(log.fileno())
        fcntl.flock(stream, fcntl.LOCK_UN)
    return value


def rollback(root=None):
    root = root or runtime_path()
    previous = json.loads((root / "registry/active.json").read_text())["previous_release_id"]
    if not previous:
        raise ValueError("No previous release to roll back to")
    return activate(previous, root)


def package_release(
    package,
    reference_hourly,
    reference_origin,
    calibration,
    *,
    calibration_audit,
    root=None,
    output=ROOT,
    status=None,
):
    root = root or runtime_path()
    frozen = require_freeze(output)
    if not calibration_audit.get("not_training_residuals"):
        raise ValueError("Calibration requires chronological out-of-sample provenance")
    if (
        len(calibration)
        and pd.Timestamp(calibration_audit["fit_cutoff"]) > calibration.origin_ts_utc.min()
    ):
        raise ValueError("Calibration model was fitted after its earliest forecast origin")
    decision = json.loads((final_directory(output) / "decision.json").read_text())
    if status is not None and status not in {decision["status"], "experimental_shadow"}:
        raise ValueError("A package cannot override a failed scientific release decision")
    directory = root / "registry/releases"
    directory.mkdir(parents=True, exist_ok=True)
    staging = directory / (".staging-" + next(tempfile._get_candidate_names()))
    staging.mkdir()
    try:
        joblib.dump(package, staging / "models.joblib", compress=3)
        features = origin_features(reference_hourly, reference_origin, protocol()["regions"])
        if not features.input_eligible.all():
            raise ValueError("Reference prediction needs complete input history")
        batch_features = (
            pd.concat(
                [
                    build_features(reference_hourly, h).loc[
                        lambda f: f.origin_ts_utc.eq(reference_origin)
                    ]
                    for h in range(1, 25)
                ],
                ignore_index=True,
            )
            .sort_values(["region_code", "horizon_hours"])
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(features[FEATURES], batch_features[FEATURES])
        expected = predict_package(package, reference_hourly, feature_rows=batch_features)
        reloaded = joblib.load(staging / "models.joblib")
        observed = predict_package(reloaded, reference_hourly, feature_rows=features)
        np.testing.assert_allclose(
            expected.prediction_mw, observed.prediction_mw, rtol=1e-10, atol=1e-8
        )
        features.to_parquet(staging / "reference_features.parquet", index=False)
        expected.to_parquet(staging / "reference_predictions.parquet", index=False)
        reference_hourly.to_parquet(staging / "reference_hourly.parquet", index=False)
        calibration.to_parquet(staging / "calibration.parquet", index=False)
        write_json_atomic(calibration_audit, staging / "calibration_provenance.json")
        readiness = add_intervals(expected, calibration)
        available = readiness.lower_mw.notna() & readiness.upper_mw.notna()
        write_json_atomic(
            {
                "reference_origin": pd.Timestamp(reference_origin).isoformat(),
                "region_horizon_pairs": len(readiness),
                "pairs_with_intervals": int(available.sum()),
                "pairs_without_intervals": int((~available).sum()),
                "counts": readiness[["region_code", "horizon_hours", "calibration_count"]].to_dict(
                    "records"
                ),
                "unavailable_intervals_are_not_filled": True,
            },
            staging / "calibration_readiness.json",
        )
        shutil.copy2(output / "freeze.json", staging / "freeze.json")
        shutil.copy2(output / "protocol.json", staging / "protocol.json")
        shutil.copy2(final_directory(output) / "decision.json", staging / "decision.json")
        if (output / NAME).exists():
            shutil.copy2(output / NAME, staging / NAME)
            shutil.copytree(
                output / "original_freeze_snapshot", staging / "original_freeze_snapshot"
            )
            if (output / "amendment_history").exists():
                shutil.copytree(output / "amendment_history", staging / "amendment_history")
            prior = staging / "final_2024"
            prior.mkdir()
            for name in ["preflight_failure.json", "access_history.jsonl"]:
                shutil.copy2(output / "final_2024" / name, prior / name)
            for name in ["data_audit.json", "sensitivity.json"]:
                shutil.copy2(final_directory(output) / name, staging / name)
        if (root / "operational_hourly.json").exists():
            shutil.copy2(root / "operational_hourly.json", staging / "training_data.json")
        manifest = {
            "created_at": stamp(),
            "status": status or decision["status"],
            "specification": frozen["chosen"]["specification"],
            "regions": protocol()["regions"],
            "horizons": list(range(1, 25)),
            "unit": "MW",
            "load_availability_hours": 2,
            "features": FEATURES,
            "fit_cutoff": package["fit_cutoff"],
            "training_audits": package["audits"],
            "dependencies": {
                name: importlib.metadata.version(name)
                for name in ["numpy", "pandas", "scikit-learn", "statsmodels", "lightgbm", "joblib"]
            },
            "files": {
                str(p.relative_to(staging)): sha256_file(p)
                for p in sorted(staging.rglob("*"))
                if p.is_file()
            },
            "serving_code_sha256": {
                name: sha256_file(Path(importlib.util.find_spec(name).origin))
                for name in [
                    "powercast.v2.features",
                    "powercast.v2.estimators",
                    "powercast.v2.metrics",
                    "powercast.v2.evidence",
                    "powercast.v2.data",
                    "powercast.features.regional",
                ]
            },
            "reference_origin": pd.Timestamp(reference_origin).isoformat(),
            "calibration_method": (
                "90-day out-of-sample rolling absolute-error quantile, minimum 200, nominal 90%"
            ),
        }
        manifest["release_id"] = identity(manifest)
        write_json_atomic(manifest, staging / "manifest.json")
        verify_release(staging)
        destination = directory / manifest["release_id"]
        staging.rename(destination)
        return manifest
    except Exception:
        shutil.rmtree(staging)
        raise


def operational_refit(hourly, *, output=ROOT, root=None):
    frozen = require_freeze(output)
    # Refitting uses a frozen specification, never a new parameter search.
    latest = hourly.loc[hourly.target_load_mw.notna(), "target_ts_utc"].max()
    cutoff = min(latest + pd.Timedelta(hours=2), pd.Timestamp(stamp()).floor("h"))
    directory = (root or runtime_path()) / "operational_refits" / cutoff.strftime("%Y%m%dT%H%MZ")
    package = fit_specification(hourly, frozen["chosen"]["specification"], cutoff, directory)
    return package, directory
