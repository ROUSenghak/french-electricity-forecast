import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from powercast.data.rte import (
    REQUIRED_FIELDS,
    RTEConfig,
    RTEValidationError,
    download_extract,
    export_parameters,
    month_ranges,
    normalized_load_frame,
    validate_raw_extract,
)

SAMPLE_CSV = """perimetre,nature,date_heure,consommation,prevision_j1,prevision_j
France,Données définitives,2024-01-01T00:00:00+00:00,53183,52800,51300
France,Données définitives,2024-01-01T00:15:00+00:00,,52900,51500
France,Données définitives,2024-01-01T00:30:00+00:00,53165,53000,51700
France,Données définitives,2024-01-01T00:45:00+00:00,,52650,51850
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


def test_validation_and_normalization_keep_half_hour_load(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")

    report = validate_raw_extract(path)
    normalized = normalized_load_frame(path)

    assert report.record_count == 4
    assert report.realized_load_count == 2
    assert normalized["consumption_mw"].tolist() == [53183.0, 53165.0]
    assert normalized["observed_at"].dt.minute.tolist() == [0, 30]
    assert str(normalized["observed_at"].dt.tz) == "UTC"


def test_validation_rejects_realized_quarter_hour_load(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    path.write_text(SAMPLE_CSV.replace(",,52900", ",53000,52900"), encoding="utf-8")

    with pytest.raises(RTEValidationError, match="restricted to half hours"):
        validate_raw_extract(path)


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
    assert len(metadata["sha256"]) == 64


def test_existing_raw_file_is_never_overwritten(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    path = tmp_path / "eco2mix-national-cons-def_20240101_20240102.csv"
    path.write_text(SAMPLE_CSV, encoding="utf-8")
    path.with_suffix(".metadata.json").write_text("{}", encoding="utf-8")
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
