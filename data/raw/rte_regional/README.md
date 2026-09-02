# Regional RTE raw data

Annual extracts from RTE's `eco2mix-regional-cons-def` dataset cover the UTC interval
2017-01-01 through 2025-01-01 at half-hour resolution for the 12 continental metropolitan
regions represented by RTE. The retained source fields are the INSEE region code and label,
source status, local date and hour, source datetime, and realized consumption in MW.

The ODRÉ `date_heure` field has a repeatable daylight-saving-time defect: each spring clock
change creates two duplicate UTC instants per region and each autumn clock change leaves two
UTC half-hours absent per region. Keep the raw files immutable and resolve these cases explicitly
when building a canonical UTC table. The source local labels are retained for that purpose.

The 2024 UTC-bounded extract ends with two half-hours per region whose local date is 2025-01-01;
RTE labels those 24 rows as consolidated rather than definitive.
