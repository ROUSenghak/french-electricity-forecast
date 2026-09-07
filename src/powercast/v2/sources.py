"""Operational downloads are isolated from development and protected evaluation data."""

import io
import json
import time
from dataclasses import replace
from datetime import date

import httpx
import pandas as pd

from powercast.data.calendar import (
    CalendarConfig,
    build_calendar_archive,
    download_calendar_sources,
    write_calendar_archive,
)
from powercast.data.manifest import sha256_file, write_json_atomic
from powercast.v2.data import aggregate_raw
from powercast.v2.protocol import stamp
from powercast.v2.runtime import LiveStore, runtime_path

ODRE = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/"


def archive_download(url, *, params=None, root=None, kind, client=None):
    root = root or runtime_path()
    directory = root / "raw" / kind
    directory.mkdir(parents=True, exist_ok=True)
    owned = client is None
    client = client or httpx.Client(timeout=120, follow_redirects=True)
    try:
        for attempt in range(3):
            try:
                response = client.get(url, params=params)
                response.raise_for_status()
                break
            except (httpx.HTTPError, OSError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        retrieved = pd.Timestamp(stamp())
        name = retrieved.strftime("%Y%m%dT%H%M%S%fZ")
        path = directory / f"{name}.json"
        with path.open("xb") as stream:
            stream.write(response.content)
        metadata = {
            "url": str(response.url),
            "retrieved_at": retrieved.isoformat(),
            "source_last_modified": response.headers.get("last-modified"),
            "source_http_date": response.headers.get("date"),
            "etag": response.headers.get("etag"),
            "sha256": sha256_file(path),
            "processing_version": "regional_v2_complete_slots_2",
            "kind": kind,
        }
        write_json_atomic(metadata, path.with_suffix(".metadata.json"))
        return path, metadata
    finally:
        if owned:
            client.close()


def fetch_demand(*, start=None, end=None, consolidated=False, root=None, client=None):
    root = root or runtime_path()
    now = pd.Timestamp(stamp())
    end = pd.Timestamp(end or now.floor("h"))
    start = pd.Timestamp(start or end - pd.Timedelta(days=9))
    dataset = "eco2mix-regional-cons-def" if consolidated else "eco2mix-regional-tr"
    where = f"date_heure >= date'{start.isoformat()}' AND date_heure < date'{end.isoformat()}'"
    path, metadata = archive_download(
        ODRE + dataset + "/exports/json",
        params={
            "where": where,
            "select": "code_insee_region,date_heure,date,heure,consommation,nature",
            "timezone": "UTC",
        },
        root=root,
        kind=dataset,
        client=client,
    )
    raw = pd.read_json(io.StringIO(path.read_text()), dtype={"code_insee_region": str})
    if raw.empty:
        raise ValueError("Demand source returned no records")
    # Documented source contracts. A later source cadence change fails validation rather than
    # converting partial quarter-hours into apparently complete half-hours.
    cadence = 30 if consolidated else 15
    hourly, audit = aggregate_raw(
        raw, start=start, end=end, cadence_minutes=cadence, retrieved_at=metadata["retrieved_at"]
    )
    source_id = metadata["sha256"] + ":" + metadata["retrieved_at"]
    store = LiveStore(root / "live.sqlite3")
    store.ingest(
        hourly,
        retrieved_at=metadata["retrieved_at"],
        source_id=source_id,
        source_kind="consolidated" if consolidated else "provisional",
    )
    metadata.update(audit)
    metadata["latest_complete_hour"] = (
        hourly.loc[hourly.target_load_mw.notna(), "target_ts_utc"].max().isoformat()
        if hourly.target_load_mw.notna().any()
        else None
    )
    write_json_atomic(metadata, path.with_suffix(".quality.json"))
    return hourly, metadata


def prepare_calendar(root=None):
    root = root or runtime_path()
    now = pd.Timestamp(stamp())
    directory = root / "calendar" / now.strftime("%Y%m%d")
    path = directory / "calendar_day.parquet"
    if path.exists():
        return pd.read_parquet(path)
    config = replace(
        CalendarConfig.from_yaml(),
        start_local=date(2025, 1, 1),
        end_local_exclusive=date(now.year + 2, 1, 1),
        raw_directory=directory / "raw",
        archive_documents=(),
        archive_intervals=(),
    )
    download_calendar_sources(config)
    school = pd.DataFrame(
        json.loads((config.raw_directory / config.school_raw_filename).read_text())
    )
    unknown = school.loc[school.zones.isin(config.zones) & school.start_date.eq(school.end_date)]
    if len(unknown):
        boundary = (
            pd.to_datetime(unknown.start_date, utc=True).dt.tz_convert("Europe/Paris").dt.date.min()
        )
        if boundary <= now.date():
            raise ValueError("School calendar contains an unresolved current interval")
        config = replace(config, end_local_exclusive=min(config.end_local_exclusive, boundary))
    build = build_calendar_archive(config)
    write_calendar_archive(build, output_directory=directory, report_directory=directory)
    # Atomic pointer, with the source directory retained as an immutable calendar vintage.
    write_json_atomic(
        {"path": str(path), "retrieved_at": stamp(), "sha256": sha256_file(path)},
        root / "calendar" / "active.json",
    )
    return build.calendar_day


def calendar_asof(root, issue):
    candidates = []
    for path in (root / "calendar").glob("*/calendar_day.parquet"):
        quality = path.parent / "calendar_data_quality.json"
        if (
            quality.exists()
            and pd.Timestamp(json.loads(quality.read_text())["generated_at"]) < issue
        ):
            candidates.append(path)
    if not candidates:
        raise ValueError("No calendar vintage retrieved before origin")
    return pd.read_parquet(sorted(candidates)[-1])


def archive_weather(root=None):
    # Regional administrative centres are explicit first archive locations, not regional
    # population-weighted temperatures. This archive is excluded from the demand release.
    locations = {
        "11": (48.8566, 2.3522),
        "24": (47.9029, 1.9093),
        "27": (47.322, 5.0415),
        "28": (49.4432, 1.0993),
        "32": (50.6292, 3.0573),
        "44": (48.5734, 7.7521),
        "52": (47.2184, -1.5536),
        "53": (48.1173, -1.6778),
        "75": (44.8378, -0.5792),
        "76": (43.6047, 1.4442),
        "84": (45.764, 4.8357),
        "93": (43.2965, 5.3698),
    }
    run = (pd.Timestamp(stamp()) - pd.Timedelta(hours=12)).floor("6h")
    path, metadata = archive_download(
        "https://single-runs-api.open-meteo.com/v1/forecast",
        params={
            "latitude": ",".join(str(v[0]) for v in locations.values()),
            "longitude": ",".join(str(v[1]) for v in locations.values()),
            "hourly": "temperature_2m",
            "forecast_days": 3,
            "timezone": "UTC",
            "models": "meteofrance_arpege_europe",
            "run": run.strftime("%Y-%m-%dT%H:%M"),
        },
        root=root,
        kind="issued_weather",
    )
    metadata.update(
        {
            "regions": list(locations),
            "locations": locations,
            "model": "meteofrance_arpege_europe",
            "model_run_timestamp": run.isoformat(),
            "run_timestamp_status": (
                "explicit UTC initialization requested from Single Runs API; "
                "not public availability time"
            ),
            "eligible_for_release": False,
        }
    )
    write_json_atomic(metadata, path.with_suffix(".metadata.json"))
    return metadata


def reconciliation(root=None):
    store = LiveStore((root or runtime_path()) / "live.sqlite3")
    with store.connect() as db:
        frame = pd.read_sql_query(
            "SELECT region,target,value,cadence,source_kind,retrieved FROM observations "
            "WHERE value IS NOT NULL ORDER BY retrieved",
            db,
        )
    latest = frame.drop_duplicates(["region", "target", "source_kind"], keep="last")
    values = latest.pivot(index=["region", "target"], columns="source_kind", values="value")
    if not {"provisional", "consolidated"}.issubset(values.columns):
        return {
            "overlapping_hours": 0,
            "status": "no overlap yet; sources are not assumed identical",
        }
    overlap = values.dropna(subset=["provisional", "consolidated"])
    difference = overlap.consolidated - overlap.provisional
    return {
        "overlapping_hours": len(overlap),
        "mean_revision_mw": float(difference.mean()) if len(overlap) else None,
        "max_absolute_revision_mw": float(difference.abs().max()) if len(overlap) else None,
        "cadence_by_source": latest.groupby("source_kind").cadence.unique().map(list).to_dict(),
        "interpretation": "Cadence and measurement revisions can both contribute to differences",
    }
