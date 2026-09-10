"""Immutable research preparation and resolution-aware operational observations."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.data.regional import load_regional_frame
from powercast.features.regional import CALENDAR_FEATURES
from powercast.v2.protocol import ROOT, protocol, require_freeze, seal_protocol, stamp

ZONES = {
    "11": "c",
    "24": "b",
    "27": "a",
    "28": "b",
    "32": "b",
    "44": "b",
    "52": "b",
    "53": "b",
    "75": "a",
    "76": "c",
    "84": "a",
    "93": "b",
}


def attach_calendar(hourly, calendar):
    frame = hourly.copy()
    local = frame.target_ts_utc.dt.tz_convert("Europe/Paris")
    frame["date_local"] = local.dt.date
    if calendar.date_local.duplicated().any():
        raise ValueError("Duplicate calendar dates")
    frame = frame.merge(calendar, on="date_local", how="left", validate="many_to_one")
    if frame.is_public_holiday.isna().any():
        raise ValueError("Calendar does not cover required target dates")
    # merge preserves left order; use the resulting UTC column to avoid index alignment traps.
    local = frame.target_ts_utc.dt.tz_convert("Europe/Paris")
    for prefix, values, period in [
        ("hour", local.dt.hour, 24),
        ("day_of_year", local.dt.dayofyear, 365.2425),
    ]:
        frame[f"target_{prefix}_sin"] = np.sin(2 * np.pi * values / period)
        frame[f"target_{prefix}_cos"] = np.cos(2 * np.pi * values / period)
    frame["target_is_weekend"] = local.dt.dayofweek.ge(5)
    frame["target_is_dst"] = local.map(lambda x: bool(x.dst()))
    frame["target_is_public_holiday"] = frame.is_public_holiday.astype(bool)
    frame["target_is_school_holiday"] = [
        row[f"is_school_holiday_zone_{ZONES[row['region_code']]}"]
        for row in frame.to_dict("records")
    ]
    if frame[CALENDAR_FEATURES].isna().any().any():
        raise ValueError("Missing regional calendar features")
    return frame.drop(columns=["date_local", *[c for c in calendar if c != "date_local"]])


def aggregate_raw(raw, *, start, end, cadence_minutes, retrieved_at=None, regions=None):
    """Require exact slot sets, reject duplicates/DST mismatches, never impute an hour.

    Cadence is a source/partition contract, not inferred from partial rows. Thus a 15-minute
    source containing only :00/:30 cannot masquerade as a complete half-hour source.
    """
    if cadence_minutes not in (15, 30):
        raise ValueError("Cadence must be explicitly 15 or 30 minutes")
    regions = list(regions or protocol()["regions"])
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if str(start.tz) != "UTC" or str(end.tz) != "UTC" or start >= end:
        raise ValueError("Require an increasing UTC period")
    frame = raw.rename(
        columns={
            "code_insee_region": "region_code",
            "date_heure": "ts_utc",
            "consommation": "value_mw",
        }
    ).copy()
    frame["region_code"] = frame.region_code.astype(str).str.zfill(2)
    if not frame.region_code.isin(regions).all():
        raise ValueError("Unknown region in source")
    frame["ts_utc"] = pd.to_datetime(frame.ts_utc, utc=True, errors="coerce")
    frame["value_mw"] = pd.to_numeric(frame.value_mw, errors="coerce")
    if frame.ts_utc.isna().any() or np.isinf(frame.value_mw).any() or frame.value_mw.lt(0).any():
        raise ValueError("Invalid source timestamp or measurement")
    frame = frame.loc[frame.ts_utc.ge(start) & frame.ts_utc.lt(end)].copy()
    raw_rows = len(frame)
    quarantined_rows = 0
    if "date" in frame and "heure" in frame:
        local = frame.ts_utc.dt.tz_convert("Europe/Paris")
        # Match the established historical quarantine: nonexistent 02:xx labels on
        # the March clock change. Retain all correctly labelled UTC slots unchanged.
        nonexistent = (
            local.dt.month.eq(3)
            & local.dt.dayofweek.eq(6)
            & local.dt.day.ge(25)
            & local.dt.hour.eq(3)
            & frame.date.astype(str).eq(local.dt.strftime("%Y-%m-%d"))
            & frame.heure.astype(str).eq("02:" + local.dt.strftime("%M"))
        )
        quarantined_rows = int(nonexistent.sum())
        frame = frame.loc[~nonexistent].copy()
    frame["hour"] = frame.ts_utc.dt.floor("h")
    invalid = frame.duplicated(["region_code", "ts_utc"], keep=False)
    invalid |= frame.ts_utc.dt.second.ne(0) | frame.ts_utc.dt.minute.mod(cadence_minutes).ne(0)
    if "date" in frame and "heure" in frame:
        local = frame.ts_utc.dt.tz_convert("Europe/Paris")
        invalid |= frame.date.astype(str).ne(local.dt.strftime("%Y-%m-%d"))
        invalid |= frame.heure.astype(str).ne(local.dt.strftime("%H:%M"))
    if retrieved_at is not None:
        retrieved_at = pd.Timestamp(retrieved_at)
        invalid |= frame.ts_utc.ge(retrieved_at)  # Future placeholders never establish freshness.
    frame["invalid"] = invalid
    grouped = frame.groupby(["region_code", "hour"], observed=True)
    result = grouped.agg(
        target_load_mw=("value_mw", "mean"),
        rows=("value_mw", "size"),
        observed_slots=("value_mw", "count"),
        invalid=("invalid", "any"),
    )
    if "nature" in frame:

        def source_status(values):
            kinds = set(values)
            if kinds == {"Données définitives"}:
                return "definitive"
            if kinds == {"Données consolidées"}:
                return "consolidated"
            if kinds == {"Données temps réel"}:
                return "provisional"
            return "mixed" if len(kinds) > 1 else "unknown"

        result["source_status"] = grouped.nature.agg(source_status)
    else:
        result["source_status"] = "unknown"
    expected = 60 // cadence_minutes
    usable = result.rows.eq(expected) & result.observed_slots.eq(expected) & ~result.invalid
    if retrieved_at is not None:
        usable &= result.index.get_level_values("hour") + pd.Timedelta(hours=1) <= retrieved_at
    result.loc[~usable, "target_load_mw"] = np.nan
    grid = pd.MultiIndex.from_product(
        [sorted(regions), pd.date_range(start, end, inclusive="left", freq="h")],
        names=["region_code", "target_ts_utc"],
    )
    result.index = result.index.set_names(grid.names)
    result = result.reindex(grid).reset_index()
    result["source_status"] = result.source_status.fillna("missing")
    result["source_cadence_minutes"] = cadence_minutes
    result["target_quality_status"] = np.where(result.target_load_mw.notna(), "complete", "missing")
    report = {
        "raw_rows": raw_rows,
        "quarantined_nonexistent_civil_rows": quarantined_rows,
        "invalid_rows": int(invalid.sum()),
        "expected_hours": len(result),
        "complete_hours": int(result.target_load_mw.notna().sum()),
        "cadence_minutes": cadence_minutes,
    }
    return result, report


def prepare_development(output=ROOT):
    seal_protocol(output)
    target = output / "development_hourly.parquet"
    if target.exists() and (output / "development_data.json").exists():
        metadata = json.loads((output / "development_data.json").read_text())
        if sha256_file(target) != metadata["hourly_sha256"]:
            raise ValueError("Development artifact changed")
        return pd.read_parquet(target)
    frame, quality, sources = load_regional_frame(
        Path.cwd(), Path("configs/regional_forecast_experiment.yaml").resolve()
    )
    keep = [
        "region_code",
        "target_ts_utc",
        "target_load_mw",
        *CALENDAR_FEATURES,
        "temperature_c",
        "temperature_roll_24h_mean_at_t",
        "temperature_roll_24h_min_at_t",
        "temperature_roll_24h_max_at_t",
    ]
    frame = frame[keep].copy()
    frame.to_parquet(target, index=False)
    write_json_atomic(
        {
            "created_at": stamp(),
            "hourly_sha256": sha256_file(target),
            "source_sha256": sources,
            "quality": quality.to_dict("records"),
        },
        output / "development_data.json",
    )
    return frame


def evaluation_history(hourly, year=2024):
    # Earliest target -> earliest origin -> start of its complete rolling window.
    lookback = max(protocol()["target"]["horizons"]) + 168 + 2 - 1
    start = pd.Timestamp(f"{year}-01-01", tz="UTC") - pd.Timedelta(hours=lookback)
    end = pd.Timestamp(f"{year}-01-01", tz="UTC")
    return hourly.loc[hourly.target_ts_utc.ge(start) & hourly.target_ts_utc.lt(end)]


def load_final_hourly(output=ROOT):
    require_freeze(output)  # This guard precedes every read of the protected source.
    from powercast.v2.amendment import amendment, final_directory, validate_source_status

    approved = amendment(output)
    source = Path("data/raw/rte_regional/eco2mix-regional-cons-def_20240101_20250101.csv")
    metadata = json.loads(source.with_suffix(".metadata.json").read_text())
    if sha256_file(source) != metadata["sha256"]:
        raise ValueError("Protected source checksum mismatch")
    if approved and metadata["sha256"] != approved["source_sha256"]:
        raise ValueError("Protected source differs from approved amendment")
    protected = output / "protected_2024"
    protected.mkdir(exist_ok=True)
    copy = protected / source.name
    if not copy.exists():
        shutil.copy2(source, copy)
        shutil.copy2(source.with_suffix(".metadata.json"), copy.with_suffix(".metadata.json"))
    if sha256_file(copy) != metadata["sha256"]:
        raise ValueError("Protected evaluation copy changed")
    source = copy
    destination = final_directory(output)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "access_history.jsonl").open("a") as stream:
        stream.write(
            json.dumps(
                {
                    "opened_at": stamp(),
                    "event": "before_protected_csv_read",
                    "source_sha256": metadata["sha256"],
                }
            )
            + "\n"
        )
    raw = pd.read_csv(source, dtype={"code_insee_region": str})
    validate_source_status(raw, approved)
    hourly, audit = aggregate_raw(
        raw, start="2024-01-01T00:00:00Z", end="2025-01-01T00:00:00Z", cadence_minutes=30
    )
    if approved:
        from powercast.v2.final_audit import quality_audit

        audit = quality_audit(hourly, raw, audit, destination)
    calendar = pd.read_parquet("artifacts/calendar/calendar_day.parquet")
    hourly = attach_calendar(hourly[["region_code", "target_ts_utc", "target_load_mw"]], calendar)
    history = evaluation_history(prepare_development(output))
    combined = (
        pd.concat([history, hourly], ignore_index=True)
        .sort_values(["region_code", "target_ts_utc"])
        .reset_index(drop=True)
    )
    return combined, {"source_sha256": sha256_file(source), **audit}
