# Raw data policy

Raw files are immutable source evidence. Never edit a downloaded file manually.

- `rte/`: national RTE éCO2mix files and checksum metadata;
- `meteo/`: official Météo-France hourly climatology bulk files and checksum metadata;
- `calendar/`: official government public-holiday JSON, Ministry school-calendar export,
  and archived Ministry calendars required before the open-data series begins.

All generated downloads are ignored by Git. The ingestion code records the source dataset,
query period, retrieval timestamp, byte size, record count, and SHA-256 checksum.
