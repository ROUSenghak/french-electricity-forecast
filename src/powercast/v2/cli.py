"""Reproducible stage commands: python -m powercast.v2.cli --help."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.amendment import final_directory
from powercast.v2.protocol import ROOT, protocol, require_freeze, seal_protocol, stamp
from powercast.v2.runtime import LiveStore, runtime_path


def operational_hourly(output, root):
    from powercast.v2.data import attach_calendar, load_final_hourly, prepare_development
    from powercast.v2.sources import calendar_asof

    require_freeze(output)
    if not (final_directory(output) / "decision.json").exists():
        raise ValueError("Operational refit follows completed final evaluation")
    development = prepare_development(output)
    final, _ = load_final_hourly(output)
    historical = pd.concat(
        [development, final.loc[final.target_ts_utc.ge("2024-01-01")]], ignore_index=True
    )
    now = pd.Timestamp(stamp())
    grid = pd.MultiIndex.from_product(
        [
            protocol()["regions"],
            pd.date_range(
                pd.Timestamp("2025-01-01", tz="UTC"),
                now.floor("h") + pd.Timedelta(hours=25),
                freq="h",
                tz="UTC",
            ),
        ],
        names=["region_code", "target_ts_utc"],
    ).to_frame(index=False)
    observed = LiveStore(root / "live.sqlite3").observations(
        grid.target_ts_utc.min(), now.floor("h"), asof=now
    )
    current = grid.merge(
        observed[["region_code", "target_ts_utc", "target_load_mw"]],
        on=["region_code", "target_ts_utc"],
        how="left",
        validate="one_to_one",
    )
    current = attach_calendar(current, calendar_asof(root, now))
    frame = (
        pd.concat([historical, current], ignore_index=True)
        .sort_values(["region_code", "target_ts_utc"])
        .reset_index(drop=True)
    )
    path = root / "operational_hourly.parquet"
    frame.to_parquet(path, index=False)
    write_json_atomic(
        {
            "created_at": stamp(),
            "sha256": sha256_file(path),
            "purpose": "frozen-specification refit only; gaps preserved",
            "rows": len(frame),
            "missing_hours": int(frame.target_load_mw.isna().sum()),
        },
        root / "operational_hourly.json",
    )
    return frame


def refit_and_package(output, root):
    from powercast.v2.evidence import fit_specification, predict_package
    from powercast.v2.features import build_features
    from powercast.v2.registry import operational_refit, package_release

    frozen = require_freeze(output)
    hourly = operational_hourly(output, root)
    now = pd.Timestamp(stamp()).floor("h")
    calibration_start = now - pd.Timedelta(days=90)
    calibration_cutoff = calibration_start - pd.Timedelta(hours=24)
    seed_identity = hashlib.sha256(
        (
            sha256_file(root / "operational_hourly.parquet")
            + json.dumps(frozen["chosen"]["specification"], sort_keys=True)
            + calibration_cutoff.isoformat()
        ).encode()
    ).hexdigest()[:16]
    directory = root / "calibration_seed" / seed_identity
    path = directory / "predictions.parquet"
    if path.exists():
        audit = json.loads((directory / "audit.json").read_text())
        if sha256_file(path) != audit["predictions_sha256"]:
            raise ValueError("Calibration checkpoint failed integrity check")
        calibration = pd.read_parquet(path)
    else:
        seed_package = fit_specification(
            hourly, frozen["chosen"]["specification"], calibration_cutoff, directory
        )
        features = pd.concat(
            [
                build_features(hourly, h).loc[
                    lambda f: (
                        f.target_ts_utc.ge(calibration_start)
                        & f.target_ts_utc.le(now - pd.Timedelta(hours=2))
                    )
                ]
                for h in range(1, 25)
            ],
            ignore_index=True,
        )
        calibration = predict_package(seed_package, hourly, feature_rows=features)
        calibration.to_parquet(path, index=False)
        write_json_atomic(
            {
                "fit_cutoff": calibration_cutoff.isoformat(),
                "latest_calibration_target": calibration.target_ts_utc.max().isoformat(),
                "source": (
                    "chronological historical out-of-sample predictions under "
                    "two-hour historical availability assumption"
                ),
                "not_training_residuals": True,
                "predictions_sha256": sha256_file(path),
                "historical_input_sha256": sha256_file(root / "operational_hourly.parquet"),
            },
            directory / "audit.json",
        )
    package, _ = operational_refit(hourly, output=output, root=root)
    reference_origin = pd.Timestamp(package["fit_cutoff"])
    if package["specification"]["family"] == "classical":
        reference = hourly
    else:
        reference = hourly.loc[
            hourly.target_ts_utc.between(
                reference_origin - pd.Timedelta(hours=169),
                reference_origin + pd.Timedelta(hours=24),
            )
        ].copy()
    manifest = package_release(
        package,
        reference,
        reference_origin,
        calibration,
        root=root,
        output=output,
        calibration_audit=json.loads((directory / "audit.json").read_text()),
    )
    write_json_atomic(manifest, root / "last_packaged_release.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--runtime", type=Path, default=runtime_path())
    sub = parser.add_subparsers(dest="command", required=True)
    for name in [
        "protocol",
        "prepare",
        "ridge",
        "classical",
        "complete",
        "freeze",
        "final",
        "diagnostics",
        "bootstrap",
        "refit",
        "worker",
        "health",
        "reconcile",
        "weather",
        "rollback",
        "compare",
        "study-status",
        "amend",
        "reports",
        "backfill",
    ]:
        sub.add_parser(name)
    lightgbm = sub.add_parser("lightgbm")
    lightgbm.add_argument("--recover-interrupted", action="store_true")
    activate = sub.add_parser("activate")
    activate.add_argument("release_id")
    backup = sub.add_parser("backup")
    backup.add_argument("destination", type=Path)
    restore = sub.add_parser("restore")
    restore.add_argument("source", type=Path)
    restore.add_argument("destination", type=Path)
    args = parser.parse_args()
    from powercast.v2 import evidence, registry, sources, study
    from powercast.v2.comparison import build_comparison
    from powercast.v2.recovery import study_status
    from powercast.v2.weather import matched_weather_study
    from powercast.v2.worker import Worker

    actions = {
        "weather": lambda: matched_weather_study(args.output),
        "protocol": lambda: seal_protocol(args.output),
        "prepare": lambda: study.prepare_features(args.output),
        "ridge": lambda: study.tune_ridge(args.output),
        "lightgbm": lambda: study.tune_lightgbm(
            args.output, recover_interrupted=args.recover_interrupted
        ),
        "compare": lambda: build_comparison(args.output),
        "study-status": lambda: study_status(args.output),
        "classical": lambda: study.classical_benchmark(args.output),
        "complete": lambda: study.complete_tabular(args.output),
        "freeze": lambda: evidence.freeze_selection(args.output),
        "final": lambda: evidence.final_evaluation(args.output),
        "refit": lambda: refit_and_package(args.output, args.runtime),
        "worker": lambda: Worker(args.runtime).run(),
        "health": lambda: LiveStore(args.runtime / "live.sqlite3").health(),
        "reconcile": lambda: sources.reconciliation(args.runtime),
        "rollback": lambda: registry.rollback(args.runtime),
    }
    from powercast.v2.amendment import seal_amendment
    from powercast.v2.backfill import backfill_history
    from powercast.v2.reporting import refresh_reports

    actions.update(
        {
            "amend": lambda: seal_amendment(args.output),
            "reports": lambda: refresh_reports(args.output, runtime=args.runtime, decorate=True),
            "backfill": lambda: backfill_history(args.runtime),
        }
    )
    if args.command == "activate":
        result = registry.activate(args.release_id, args.runtime)
    elif args.command == "backup":
        result = str(LiveStore(args.runtime / "live.sqlite3").backup(args.destination))
    elif args.command == "restore":
        result = str(LiveStore.restore(args.source, args.destination).path)
    elif args.command == "bootstrap":
        _, demand = sources.fetch_demand(root=args.runtime)
        sources.prepare_calendar(args.runtime)
        try:
            weather = sources.archive_weather(args.runtime)
        except Exception as exc:
            weather = {"status": "challenger_archive_unavailable", "error": str(exc)}
        result = {"demand": demand, "calendar": "prepared", "weather_challenger": weather}
    elif args.command == "diagnostics":
        for path in (args.output / "predictions").glob("*/manifest.json"):
            evidence.diagnostics(
                evidence.read_predictions(path.parent),
                args.output / "diagnostics" / path.parent.name,
            )
        result = "Diagnostics saved"
    else:
        result = actions[args.command]()
    if result is not None:
        print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
