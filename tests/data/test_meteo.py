import gzip
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from powercast.data.meteo import (
    HourlyResource,
    MeteoConfig,
    MeteoValidationError,
    StationConfig,
    build_meteo_archive,
    discover_hourly_resources,
    download_hourly_resource,
)

HEADER = "NUM_POSTE;NOM_USUEL;LAT;LON;ALTI;AAAAMMJJHH;T;QT\n"


def make_config(tmp_path: Path, station_count: int = 8) -> MeteoConfig:
    stations = tuple(
        StationConfig(
            station_id=f"{index:02d}000001",
            expected_name=f"STATION-{index}",
            department=f"{index:02d}",
            geographic_role=f"role-{index}",
        )
        for index in range(1, station_count + 1)
    )
    return MeteoConfig(
        dataset_id="donnees-climatologiques-de-base-horaires",
        publisher="Météo-France",
        source_page="https://example.test/dataset",
        api_url="https://example.test/api/dataset",
        license_name="Open Licence 2.0",
        raw_directory=tmp_path,
        default_start_utc=pd.Timestamp("2024-01-01T00:00:00Z"),
        default_end_utc=pd.Timestamp("2024-01-01T02:00:00Z"),
        timeout_seconds=10,
        max_attempts=2,
        retry_backoff_seconds=0,
        stations=stations,
    )


def resource(department: str, url: str = "https://example.test/H.csv.gz") -> HourlyResource:
    return HourlyResource(
        resource_id=f"resource-{department}",
        title=f"HOR_departement_{department}_periode_2020-2024",
        department=department,
        start_year=2020,
        end_year=2024,
        url=url,
        last_modified="2026-01-01T00:00:00Z",
        filesize=None,
    )


def write_raw_files(config: MeteoConfig, *, mixed_quality: bool = False) -> None:
    for station in config.stations:
        rows = [HEADER]
        for hour, temperature in [("2024010100", 10.0), ("2024010101", 12.0)]:
            quality = (
                2 if mixed_quality and station == config.stations[0] and hour.endswith("01") else 1
            )
            rows.append(
                f"{station.station_id};{station.expected_name};48.0;2.0;100;"
                f"{hour};{temperature};{quality}\n"
            )
        path = config.raw_directory / f"H_{station.department}_previous-2020-2024.csv.gz"
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.writelines(rows)
        metadata = {"sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest()}
        Path(f"{path}.metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def test_discovery_selects_overlapping_department_resources() -> None:
    config = make_config(Path("unused"))
    resources = [
        {
            "id": f"id-{index}",
            "title": f"HOR_departement_{index:02d}_periode_2020-2024",
            "url": f"https://example.test/H_{index:02d}.csv.gz",
        }
        for index in range(1, 9)
    ]
    response = httpx.Response(
        200,
        json={"slug": config.dataset_id, "resources": resources},
        request=httpx.Request("GET", config.api_url),
    )
    client = httpx.Client(transport=httpx.MockTransport(lambda request: response))

    try:
        discovered = discover_hourly_resources(config, client=client)
    finally:
        client.close()

    assert len(discovered) == 8
    assert {item.department for item in discovered} == {f"{index:02d}" for index in range(1, 9)}


def test_download_is_immutable_and_checksum_verified(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    content = gzip.compress(HEADER.encode())
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, content=content, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = download_hourly_resource(config, resource("01"), client=client)
        second = download_hourly_resource(config, resource("01"), client=client)

    assert first.skipped_existing is False
    assert second.skipped_existing is True
    assert first.sha256 == second.sha256
    assert request_count == 1


def test_build_preserves_utc_grid_and_computes_median(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_raw_files(config)

    build = build_meteo_archive(config)

    assert len(build.hourly) == 16
    assert str(build.hourly["ts_utc"].dt.tz) == "UTC"
    assert build.national["temperature_c"].tolist() == [10.0, 12.0]
    assert build.national["station_count"].tolist() == [8, 8]
    assert build.quality["national_quality"]["imputation_performed"] is False
    assert build.quality["duplicate_station_hour_rows"] == 0
    assert build.quality["station_quality"][0]["maximum_consecutive_missing_hours"] == 0


def test_doubtful_temperature_is_retained_but_excluded_from_median(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_raw_files(config, mixed_quality=True)

    build = build_meteo_archive(config)
    doubtful = build.hourly[build.hourly["temperature_quality_code"].eq(2)]

    assert doubtful["temperature_c"].tolist() == [12.0]
    assert doubtful["temperature_quality_status"].tolist() == ["doubtful"]
    assert build.national.loc[1, "station_count"] == 7
    assert build.quality["national_quality"]["doubtful_values_excluded_from_median"] == 1


def test_duplicate_station_hour_fails_loudly(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    write_raw_files(config)
    first = config.stations[0]
    path = config.raw_directory / f"H_{first.department}_previous-2020-2024.csv.gz"
    with gzip.open(path, "at", encoding="utf-8") as stream:
        stream.write(f"{first.station_id};{first.expected_name};48.0;2.0;100;2024010100;10.0;1\n")
    metadata_path = Path(f"{path}.metadata.json")
    metadata_path.write_text(
        json.dumps({"sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )

    with pytest.raises(MeteoValidationError, match="Duplicate station/hour"):
        build_meteo_archive(config)
