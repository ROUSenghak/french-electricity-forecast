"""Check protected-source quality metadata without reading consumption values."""

import json
from pathlib import Path

SOURCE_METADATA = Path(
    "data/raw/rte_regional/eco2mix-regional-cons-def_20240101_20250101.metadata.json"
)


def check_final_source_metadata(path=SOURCE_METADATA, output=None):
    metadata = json.loads(path.read_text())
    validation = metadata["validation"]
    counts = validation.get("source_status_counts", {})
    total = validation["record_count"]
    if output is not None:
        from powercast.v2.amendment import amendment

        approved = amendment(output)
        if approved:
            if (
                metadata["sha256"] != approved["source_sha256"]
                or counts != {"Données définitives": 210792, "Données consolidées": 24}
                or total != 210816
            ):
                raise ValueError("Metadata differs from the approved source snapshot")
            return {
                "records": total,
                "consumption_values_read": False,
                "source_quality": "documented_boundary_exception",
                "exact_keys_and_DST_validation": "required by loader before fitting",
            }
    if (
        not counts
        or total <= 0
        or sum(counts.values()) != total
        or counts.get("Données définitives", 0) != total
    ):
        raise ValueError(
            "Protected-source metadata does not satisfy the frozen definitive-only loader: "
            f"{counts}. No consumption values were read by this preflight. "
            "Preserve the failed attempt; do not silently change quality rules or retune."
        )
    return {"source_quality": "definitive", "records": total, "consumption_values_read": False}


if __name__ == "__main__":
    from powercast.v2.protocol import ROOT

    print(json.dumps(check_final_source_metadata(output=ROOT), indent=2))
