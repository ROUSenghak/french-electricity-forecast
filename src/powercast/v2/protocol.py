"""Immutable scientific protocol and explicit protected-evaluation boundary."""

import importlib.metadata
import json
from pathlib import Path

import pandas as pd
import yaml

from powercast.data.manifest import sha256_file, write_json_atomic

DEFAULT_PROTOCOL = Path("configs/regional_release_v2.yaml")
ROOT = Path("artifacts/regional_release_v2")
REPORTS = Path("reports/regional_release_v2")


def protocol():
    result = yaml.safe_load(DEFAULT_PROTOCOL.read_text())
    if result["protocol_version"] != 2 or result["target"]["load_availability_hours"] != 2:
        raise ValueError("Unsupported release protocol")
    return result


def stamp():
    return pd.Timestamp.now(tz="UTC").isoformat()


def code_hashes():
    return {str(p): sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def seal_protocol(output=ROOT):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    value = {"protocol": protocol(), "source_sha256": sha256_file(DEFAULT_PROTOCOL)}
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError("Protocol changed: start a new release directory")
    else:
        write_json_atomic(value, path)
    return value


def require_freeze(output=ROOT):
    path = output / "freeze.json"
    if not path.exists():
        raise ValueError("Protected 2024 access requires a frozen development selection")
    value = json.loads(path.read_text())
    from powercast.v2.amendment import amendment

    approved = amendment(output)
    if value["protocol_sha256"] != sha256_file(DEFAULT_PROTOCOL):
        raise ValueError("Protocol differs from frozen selection")
    for name, expected in value["scientific_code_sha256"].items():
        if approved and name in approved["code_sha256"]:
            expected = approved["code_sha256"][name]
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"Frozen scientific implementation changed: {name}")
    for name, expected in value.get("dependencies", {}).items():
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"Frozen dependency changed: {name}")
    if value.get("uv_lock_sha256") and sha256_file(Path("uv.lock")) != value["uv_lock_sha256"]:
        raise ValueError("Dependency lock differs from frozen selection")
    for name, expected in value.get("external_inputs_sha256", {}).items():
        if sha256_file(Path(name)) != expected:
            raise ValueError(f"Frozen external input changed: {name}")
    data_digest = value.get("development_data_sha256")
    if data_digest and sha256_file(output / "development_hourly.parquet") != data_digest:
        raise ValueError("Frozen development data changed")
    for name, expected in value.get("evidence_sha256", {}).items():
        if sha256_file(output / name) != expected:
            raise ValueError(f"Frozen development evidence changed: {name}")
    return value


def origin(value):
    value = pd.Timestamp(value)
    if value.tzinfo is None or pd.isna(value):
        raise ValueError("Origin must include a timezone")
    value = value.tz_convert("UTC")
    if value != value.floor("h"):
        raise ValueError("Origin must be an exact UTC hour")
    return value
