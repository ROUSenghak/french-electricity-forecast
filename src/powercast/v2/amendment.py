"""A linked, immutable exception; the original method freeze is never rewritten."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.protocol import ROOT, protocol, stamp

NAME = "source_quality_amendment_1.json"
DIRECTORY = "final_2024_amendment_1"
SOURCE = Path("data/raw/rte_regional/eco2mix-regional-cons-def_20240101_20250101.csv")
ALLOWED_CHANGES = {
    "src/powercast/v2/data.py",
    "src/powercast/v2/evidence.py",
    "src/powercast/v2/protocol.py",
}
EXTRA_CODE = [__file__, "src/powercast/v2/final_audit.py", "src/powercast/v2/preflight.py"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def amendment(output=ROOT):
    path = output / NAME
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if value["amendment_id"] != digest({k: v for k, v in value.items() if k != "amendment_id"}):
        raise ValueError("Amendment identity mismatch")
    if value["parent_freeze_sha256"] != sha256_file(output / "freeze.json"):
        raise ValueError("Amendment parent freeze changed")
    if value["evaluation_directory"] != DIRECTORY:
        raise ValueError("Unexpected amended evaluation directory")
    for name, expected in value["code_sha256"].items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"Amended implementation changed: {name}")
    for name, expected in value["original_code_sha256"].items():
        if sha256_file(output / "original_freeze_snapshot" / name) != expected:
            raise ValueError(f"Original frozen implementation changed: {name}")
    for name, expected in value["prior_evidence_sha256"].items():
        if sha256_file(output / name) != expected:
            raise ValueError(f"Original evaluation evidence changed: {name}")
    return value


def final_directory(output=ROOT):
    # Routing reads identity metadata; scientific callers additionally use require_freeze.
    return output / (DIRECTORY if (output / NAME).exists() else "final_2024")


def evaluation_identity(output=ROOT):
    value = amendment(output)
    return value["amendment_id"] if value else sha256_file(output / "freeze.json")


def seal_amendment(output=ROOT):
    if (output / NAME).exists():
        return amendment(output)
    if any(
        (output / p).exists()
        for p in [
            "final_2024/decision.json",
            "final_2024/chosen/models.joblib",
            f"{DIRECTORY}/chosen/models.joblib",
        ]
    ):
        raise ValueError("Cannot amend after final fitting/scoring has begun")
    original = json.loads((output / "freeze.json").read_text())
    for name, expected in original["scientific_code_sha256"].items():
        if sha256_file(output / "original_freeze_snapshot" / name) != expected:
            raise ValueError(f"Missing verified original snapshot: {name}")
        if name not in ALLOWED_CHANGES and sha256_file(Path(name)) != expected:
            raise ValueError(f"Unapproved scientific change: {name}")
    failure = json.loads((output / "final_2024/preflight_failure.json").read_text())
    if any(
        failure[k]
        for k in ["final_models_fitted", "final_predictions_created", "final_scores_computed"]
    ):
        raise ValueError("Previous attempt already produced final model evidence")
    metadata = json.loads(SOURCE.with_suffix(".metadata.json").read_text())
    if metadata["sha256"] != failure["source_sha256"] or sha256_file(SOURCE) != metadata["sha256"]:
        raise ValueError("Exception must use the preserved failed-attempt source")
    value = {
        "created_at": stamp(),
        "parent_freeze_sha256": sha256_file(output / "freeze.json"),
        "evaluation_directory": DIRECTORY,
        "source_sha256": metadata["sha256"],
        "reason": (
            "Allow the 24 documented consolidated half-hours at the UTC/civil-year "
            "boundary; preserve DST and missing-input rules."
        ),
        "exception_keys": [
            [r, t]
            for r in protocol()["regions"]
            for t in ["2024-12-31T23:00:00+00:00", "2024-12-31T23:30:00+00:00"]
        ],
        "exception_status": "Données consolidées",
        "primary": "All eligible 2024 targets, including the documented exception",
        "sensitivity": "Same predictions; definitive targets only; never choose the better score",
        "hold_if_sensitivity_gate_changes": True,
        "previous_protected_csv_read": True,
        "previous_final_predictions_or_scores": False,
        "model_features_parameters_metrics_thresholds_changed": False,
        "code_sha256": {
            str(Path(p).relative_to(Path.cwd()) if Path(p).is_absolute() else Path(p)): sha256_file(
                Path(p)
            )
            for p in [*ALLOWED_CHANGES, *EXTRA_CODE]
        },
        "original_code_sha256": original["scientific_code_sha256"],
        "prior_evidence_sha256": {
            p: sha256_file(output / p)
            for p in [
                "final_2024/preflight_failure.json",
                "final_2024/access_history.jsonl",
                "original_freeze_snapshot/freeze.json",
                "original_freeze_snapshot/protocol.json",
            ]
        },
    }
    value["amendment_id"] = digest(value)
    write_json_atomic(value, output / NAME)
    from powercast.v2.protocol import require_freeze

    require_freeze(output)
    return value


def validate_source_status(raw, approval):
    """Validate exact keys independently of consumption values and model errors."""
    if approval is None:
        if not raw.nature.eq("Données définitives").all():
            raise ValueError("Final evaluation requires definitive labels")
        return
    nonfinal = raw.loc[~raw.nature.eq("Données définitives")]
    times = pd.to_datetime(nonfinal.date_heure, utc=True)
    keys = list(
        zip(
            nonfinal.code_insee_region.astype(str).str.zfill(2),
            times.map(lambda t: t.isoformat()),
            strict=True,
        )
    )
    expected = {tuple(k) for k in approval["exception_keys"]}
    if (
        len(keys) != len(expected)
        or set(keys) != expected
        or not nonfinal.nature.eq(approval["exception_status"]).all()
    ):
        raise ValueError("Source status differs from the exact approved 24-record exception")
