# Raw data policy

Raw files are immutable source evidence. Never edit a downloaded file manually.

- `rte/`: national RTE éCO2mix files and checksum metadata;
- `meteo/`: future Météo-France ingestion;
- `calendar/`: future official holiday ingestion.

All generated downloads are ignored by Git. The ingestion code records the source dataset,
query period, retrieval timestamp, byte size, record count, and SHA-256 checksum.
