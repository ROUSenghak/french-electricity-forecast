"""Resumable operational history; never writes to frozen research sources."""

import pandas as pd

from powercast.data.manifest import write_json_atomic
from powercast.v2.protocol import stamp
from powercast.v2.sources import fetch_demand


def backfill_history(root, *, start="2025-01-01T00:00:00Z", end=None):
    import json

    start, end = pd.Timestamp(start), pd.Timestamp(end or stamp()).floor("h")
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("Backfill requires increasing timezone-aware boundaries")
    directory = root / "backfill"
    directory.mkdir(parents=True, exist_ok=True)
    cursor = start
    parts = []
    while cursor < end:
        stop = min(cursor + pd.offsets.MonthBegin(1), end)
        key = cursor.strftime("%Y%m%dT%H%M") + "_" + stop.strftime("%Y%m%dT%H%M")
        path = directory / f"{key}.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        # Completed, fully covered closed periods need no repeat bulk download.
        if previous.get("complete_grid"):
            parts.append(previous)
            cursor = stop
            continue
        record = {
            "start": cursor.isoformat(),
            "end_exclusive": stop.isoformat(),
            "attempted_at": stamp(),
        }
        write_json_atomic({**record, "state": "fetching"}, directory / "status.json")
        try:
            _, audit = fetch_demand(start=cursor, end=stop, consolidated=True, root=root)
            record.update(
                state="archived",
                audit=audit,
                complete_grid=audit["complete_hours"] == audit["expected_hours"],
            )
        except Exception as exc:
            record.update(
                state="unavailable", complete_grid=False, error=f"{type(exc).__name__}: {exc}"
            )
        write_json_atomic(record, path)
        parts.append(record)
        cursor = stop
    # Current continuation is a separate vintage. Gaps between feeds remain explicit.
    _, live = fetch_demand(root=root)
    result = {
        "completed_at": stamp(),
        "periods": parts,
        "live": live,
        "all_historical_grids_complete": all(p.get("complete_grid", False) for p in parts),
        "missing_periods_are_not_imputed": True,
    }
    write_json_atomic(result, directory / "status.json")
    return result
