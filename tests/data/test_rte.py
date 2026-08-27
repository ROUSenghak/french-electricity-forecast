import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from powercast.data.manifest import sha256_file
from powercast.data.rte import (
    REQUIRED_FIELDS,
    RTEConfig,
    RTEValidationError,
    aggregate_hourly_load,
    build_rte_archive,
    download_extract,
    export_parameters,
    month_ranges,
    normalize_load_records,
    normalized_load_frame,
    validate_raw_extract,
)

SAMPLE_CSV = """perimetre,nature,date,heure,date_heure,consommation,prevision_j1,prevision_j,fioul
France,Données définitives,2024-01-01,01:00,2024-01-01T00:00:00+00:00,53183,52800,51300,100
France,Données définitives,2024-01-01,01:15,2024-01-01T00:15:00+00:00,,52900,51500,
France,Données définitives,2024-01-01,01:30,2024-01-01T00:30:00+00:00,53165,53000,51700,102
France,Données définitives,2024-01-01,01:45,2024-01-01T00:45:00+00:00,,52650,51850,
"""


def make_config(raw_directory: Path) -> RTEConfig:
    return RTEConfig(
        dataset_id="eco2mix-national-cons-def",
        publisher="RTE",
        source_page="https://example.test/source",
        catalog_url="https://example.test/catalog",
        export_url="https://example.test/export.csv",
        fields=REQUIRED_FIELDS,
        raw_directory=raw_directory,
        default_start=date(2016, 1, 1),
        default_end_exclusive=date(2025, 1, 1),
        timeout_seconds=10,
        max_attempts=3,
        retry_backoff_seconds=0,
    )


def test_month_ranges_preserve_half_open_period() -> None:
    ranges = month_ranges(date(2024, 1, 15), date(2024, 3, 2))

    assert ranges == [
        (date(2024, 1, 15), date(2024, 2, 1)),
        (date(2024, 2, 1), date(2024, 3, 1)),
        (date(2024, 3, 1), date(2024, 3, 2)),
    ]


def test_export_query_is_utc_and_end_exclusive(tmp_path: Path) -> None:
    parameters = export_parameters(make_config(tmp_path), date(2024, 1, 1), date(2024, 1, 2))

    assert "date_heure >= '2024-01-01T00:00:00Z'" in parameters["where"]
    assert "date_heure < '2024-01-02T00:00:00Z'" in parameters["where"]
    assert parameters["timezone"] == "UTC"
    assert "select" not in parameters


def test_validation_and_normalization_keep_half_hour_load(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")

    report = validate_raw_extract(path)
    normalized = normalized_load_frame(path)

    assert report.record_count == 4
    assert report.realized_load_count == 2
    assert report.column_count == 9
    assert report.columns[-1] == "fioul"
    assert report.duplicate_timestamp_count == 0
    assert report.missing_quarter_hour_count == 0
    assert report.local_time_mismatch_count == 0
    assert normalized["load_mw"].tolist() == [53183.0, 53165.0]
    assert normalized["ts_utc"].dt.minute.tolist() == [0, 30]
    assert str(normalized["ts_utc"].dt.tz) == "UTC"
    assert "fioul" not in normalized.columns


def test_validation_rejects_realized_quarter_hour_load(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(SAMPLE_CSV.replace(",,52900", ",53000,52900"), encoding="utf-8")

    with pytest.raises(RTEValidationError, match="restricted to half hours"):
        validate_raw_extract(path)


def test_dst_anomalies_are_reported_without_changing_raw_file(tmp_path: Path) -> None:
    path = tmp_path / "dst.csv"
    source = """perimetre,nature,date,heure,date_heure,consommation,prevision_j1,prevision_j
France,Données définitives,2024-03-31,02:00,2024-03-31T01:00:00+00:00,47000,46900,46800
France,Données définitives,2024-03-31,03:00,2024-03-31T01:00:00+00:00,46500,46400,46300
"""
    path.write_text(source, encoding="utf-8")
    original_bytes = path.read_bytes()

    report = validate_raw_extract(path)

    assert report.duplicate_timestamp_count == 1
    assert report.missing_quarter_hour_count == 0
    assert report.local_time_mismatch_count == 1
    assert path.read_bytes() == original_bytes
    with pytest.raises(RTEValidationError, match="do not map to real instants"):
        normalized_load_frame(path)


def test_download_writes_data_and_checksum_metadata(tmp_path: Path) -> None:
    config = make_config(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["timezone"] == "UTC"
        return httpx.Response(
            200,
            content=SAMPLE_CSV.encode(),
            headers={"content-type": "text/csv; charset=utf-8"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_extract(config, date(2024, 1, 1), date(2024, 1, 2), client=client)

    data_path = Path(result.data_path)
    metadata = json.loads(Path(result.metadata_path).read_text(encoding="utf-8"))
    assert data_path.exists()
    assert result.validation.realized_load_count == 2
    assert metadata["dataset_id"] == "eco2mix-national-cons-def"
    assert metadata["validation"]["record_count"] == 4
    assert metadata["validation"]["column_count"] == 9
    assert metadata["validation"]["columns"][-1] == "fioul"
    assert metadata["validation"]["duplicate_timestamp_count"] == 0
    assert metadata["validation"]["missing_quarter_hour_count"] == 0
    assert len(metadata["sha256"]) == 64


def test_download_retries_transient_server_errors(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, request=request)
        return httpx.Response(
            200,
            content=SAMPLE_CSV.encode(),
            headers={"content-type": "text/csv; charset=utf-8"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = download_extract(config, date(2024, 1, 1), date(2024, 1, 2), client=client)

    assert attempts == 3
    assert result.validation.column_count == 9


def test_existing_raw_file_is_never_overwritten(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    path = tmp_path / "eco2mix-national-cons-def_20240101_20240102.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")
    path.with_suffix(".metadata.json").write_text(
        json.dumps({"sha256": sha256_file(path)}), encoding="utf-8"
    )
    client = httpx.Client(
        transport=httpx.MockTransport(lambda request: pytest.fail("network should not be called"))
    )

    try:
        result = download_extract(config, date(2024, 1, 1), date(2024, 1, 2), client=client)
    finally:
        client.close()

    assert result.skipped_existing is True
    assert path.read_text(encoding="utf-8") == SAMPLE_CSV


def test_official_yaml_configuration_loads() -> None:
    config = RTEConfig.from_yaml(Path("configs/rte.yaml"))

    assert config.dataset_id == "eco2mix-national-cons-def"
    assert config.default_start == date(2016, 1, 1)
    assert "date_heure" in config.fields
    assert config.max_attempts == 3


def test_spring_nonexistent_rows_are_quarantined_not_deduplicated() -> None:
    frame = pd.DataFrame(
        {
            "perimetre": ["France", "France", "France", "France"],
            "nature": ["Données définitives"] * 4,
            "date": ["2024-03-31"] * 4,
            "heure": ["02:00", "03:00", "02:30", "03:30"],
            "date_heure": [
                "2024-03-31T01:00:00+00:00",
                "2024-03-31T01:00:00+00:00",
                "2024-03-31T01:30:00+00:00",
                "2024-03-31T01:30:00+00:00",
            ],
            "consommation": [47000, 46500, 47100, 46600],
            "prevision_j1": [46000] * 4,
            "prevision_j": [46100] * 4,
        }
    )

    result = normalize_load_records(frame, source_path=Path("spring.csv"))

    assert result.normalized["load_mw"].tolist() == [46500.0, 46600.0]
    assert result.normalized["ts_utc"].is_unique
    assert result.quarantined["source_hour"].tolist() == ["02:00", "02:30"]
    assert result.quarantined["load_mw"].tolist() == [47000, 47100]


def test_autumn_repeated_local_hour_maps_to_distinct_utc_instants() -> None:
    frame = pd.DataFrame(
        {
            "perimetre": ["France", "France"],
            "nature": ["Données définitives"] * 2,
            "date": ["2024-10-27"] * 2,
            "heure": ["02:00", "02:00"],
            "date_heure": [
                "2024-10-27T00:00:00+00:00",
                "2024-10-27T01:00:00+00:00",
            ],
            "consommation": [40000, 39000],
            "prevision_j1": [41000] * 2,
            "prevision_j": [40500] * 2,
        }
    )

    result = normalize_load_records(frame, source_path=Path("autumn.csv"))

    assert result.quarantined.empty
    assert result.normalized["ts_utc"].astype(str).tolist() == [
        "2024-10-27 00:00:00+00:00",
        "2024-10-27 01:00:00+00:00",
    ]


def test_hourly_aggregation_requires_two_elapsed_half_hours() -> None:
    half_hour = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T08:00:00Z", "2024-01-01T08:30:00Z"], utc=True),
            "load_mw": [58000.0, 60000.0],
            "source_status": ["Données définitives", "Données définitives"],
        }
    )

    hourly = aggregate_hourly_load(
        half_hour,
        start_utc="2024-01-01T08:00:00Z",
        end_utc="2024-01-01T09:00:00Z",
    )

    assert hourly.loc[0, "load_mw"] == 59000.0
    assert hourly.loc[0, "observation_count"] == 2
    assert hourly.loc[0, "target_quality_status"] == "definitive"


def test_hourly_aggregation_represents_mixed_source_quality() -> None:
    half_hour = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T08:00:00Z", "2024-01-01T08:30:00Z"], utc=True),
            "load_mw": [58000.0, 60000.0],
            "source_status": ["Données définitives", "Données consolidées"],
        }
    )

    hourly = aggregate_hourly_load(
        half_hour,
        start_utc="2024-01-01T08:00:00Z",
        end_utc="2024-01-01T09:00:00Z",
    )

    assert hourly.loc[0, "load_mw"] == 59000.0
    assert hourly.loc[0, "target_quality_status"] == "mixed"


def test_incomplete_hour_is_retained_as_missing() -> None:
    half_hour = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T08:00:00Z"], utc=True),
            "load_mw": [58000.0],
            "source_status": ["Données définitives"],
        }
    )

    hourly = aggregate_hourly_load(
        half_hour,
        start_utc="2024-01-01T08:00:00Z",
        end_utc="2024-01-01T09:00:00Z",
    )

    assert hourly.loc[0, "observation_count"] == 1
    assert pd.isna(hourly.loc[0, "load_mw"])
    assert hourly.loc[0, "target_quality_status"] == "incomplete"


def test_empty_expected_hour_is_retained_without_target_imputation() -> None:
    half_hour = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-01-01T08:00:00Z", "2024-01-01T08:30:00Z"], utc=True),
            "load_mw": [58000.0, 60000.0],
            "source_status": ["Données définitives", "Données définitives"],
        }
    )

    hourly = aggregate_hourly_load(
        half_hour,
        start_utc="2024-01-01T08:00:00Z",
        end_utc="2024-01-01T10:00:00Z",
    )

    assert hourly.loc[1, "observation_count"] == 0
    assert pd.isna(hourly.loc[1, "load_mw"])
    assert hourly.loc[1, "target_quality_status"] == "missing"


def test_local_2025_boundary_record_is_kept_inside_2024_utc_period() -> None:
    frame = pd.DataFrame(
        {
            "perimetre": ["France"],
            "nature": ["Données consolidées"],
            "date": ["2025-01-01"],
            "heure": ["00:00"],
            "date_heure": ["2024-12-31T23:00:00+00:00"],
            "consommation": [64756],
            "prevision_j1": [64000],
            "prevision_j": [64500],
        }
    )

    result = normalize_load_records(frame, source_path=Path("boundary.csv"))

    assert result.quarantined.empty
    assert result.normalized.loc[0, "source_date"] == "2025-01-01"
    assert str(result.normalized.loc[0, "ts_utc"]) == "2024-12-31 23:00:00+00:00"


def test_boundary_consolidated_quality_survives_hourly_aggregation() -> None:
    half_hour = pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(["2024-12-31T23:00:00Z", "2024-12-31T23:30:00Z"], utc=True),
            "load_mw": [64756.0, 64518.0],
            "source_status": ["Données consolidées", "Données consolidées"],
        }
    )

    hourly = aggregate_hourly_load(
        half_hour,
        start_utc="2024-12-31T23:00:00Z",
        end_utc="2025-01-01T00:00:00Z",
    )

    assert hourly.loc[0, "ts_utc"] == pd.Timestamp("2024-12-31T23:00:00Z")
    assert hourly.loc[0, "load_mw"] == 64637.0
    assert hourly.loc[0, "target_quality_status"] == "consolidated"


def test_repository_archive_verifies_every_2016_2024_dst_transition() -> None:
    raw_directory = Path("data/raw/rte")
    if len(list(raw_directory.glob("eco2mix-national-cons-def_*.csv"))) < 108:
        pytest.skip("full immutable RTE archive is not present")

    build = build_rte_archive(raw_directory)

    assert build.half_hour["ts_utc"].is_unique
    assert len(build.quality["dst_transition_checks"]) == 18
    assert all(check["passed"] for check in build.quality["dst_transition_checks"])
    assert build.quality["timestamp_quality"]["missing_expected_half_hour_timestamps"] == 18
    assert build.quality["hourly_quality"]["observation_count_not_2"] == 9
    assert build.quality["hourly_quality"]["target_quality_status_distribution"] == {
        "consolidated": 1,
        "definitive": 78902,
        "missing": 9,
    }
