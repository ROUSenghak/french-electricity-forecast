from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from powercast.data.calendar import (
    CalendarConfig,
    CalendarValidationError,
    SchoolInterval,
    build_calendar_day,
    school_intervals_from_records,
)


def test_school_source_instants_become_half_open_paris_dates() -> None:
    config = replace(CalendarConfig.from_yaml(), archive_intervals=())
    records = [
        {
            "description": "Vacances de la Toussaint",
            "population": "-",
            "start_date": "2024-10-18T22:00:00+00:00",
            "end_date": "2024-11-03T23:00:00+00:00",
            "location": "Paris",
            "zones": "Zone C",
            "annee_scolaire": "2024-2025",
        },
        {
            "description": "Vacances de la Toussaint",
            "population": "-",
            "start_date": "2024-10-18T22:00:00+00:00",
            "end_date": "2024-11-03T23:00:00+00:00",
            "location": "Versailles",
            "zones": "Zone C",
            "annee_scolaire": "2024-2025",
        },
        {
            "description": "Vacances d'Été",
            "population": "Enseignants",
            "start_date": "2024-07-05T22:00:00+00:00",
            "end_date": "2024-09-01T22:00:00+00:00",
            "location": "Paris",
            "zones": "Zone C",
            "annee_scolaire": "2023-2024",
        },
    ]

    intervals, counts = school_intervals_from_records(records, config)

    assert intervals == [
        SchoolInterval(
            zone="Zone C",
            name="Vacances de la Toussaint",
            start=date(2024, 10, 19),
            end_exclusive=date(2024, 11, 4),
            source_id="fr-en-calendrier-scolaire",
        )
    ]
    assert counts["teacher_or_other_metropolitan_records_excluded"] == 1


def test_school_academies_must_agree_within_zone() -> None:
    config = replace(CalendarConfig.from_yaml(), archive_intervals=())
    records = [
        {
            "description": "Vacances de Noël",
            "population": "-",
            "start_date": "2023-12-22T23:00:00+00:00",
            "end_date": end,
            "location": location,
            "zones": "Zone A",
            "annee_scolaire": "2023-2024",
        }
        for end, location in [
            ("2024-01-07T23:00:00+00:00", "Bordeaux"),
            ("2024-01-08T23:00:00+00:00", "Lyon"),
        ]
    ]

    with pytest.raises(CalendarValidationError, match="disagree"):
        school_intervals_from_records(records, config)


def test_complete_calendar_preserves_names_and_zone_indicators() -> None:
    frame = build_calendar_day(
        start_local=date(2024, 1, 1),
        end_local_exclusive=date(2024, 1, 5),
        public_holidays={date(2024, 1, 1): "1er janvier"},
        school_intervals=[
            SchoolInterval(
                zone="Zone A",
                name="Vacances de Noël",
                start=date(2023, 12, 23),
                end_exclusive=date(2024, 1, 3),
                source_id="fixture",
            )
        ],
    )

    assert frame["date_local"].tolist() == [
        date(2024, 1, 1),
        date(2024, 1, 2),
        date(2024, 1, 3),
        date(2024, 1, 4),
    ]
    assert frame["is_public_holiday"].tolist() == [True, False, False, False]
    assert frame["public_holiday_name"].tolist()[0] == "1er janvier"
    assert frame["is_school_holiday_zone_a"].tolist() == [True, True, False, False]
    assert not frame["is_school_holiday_zone_b"].any()


def test_final_utc_hour_joins_to_local_2025_new_year() -> None:
    final_utc_hour = pd.Timestamp("2024-12-31T23:00:00Z")
    local_date = final_utc_hour.tz_convert("Europe/Paris").date()
    frame = build_calendar_day(
        start_local=date(2025, 1, 1),
        end_local_exclusive=date(2025, 1, 2),
        public_holidays={date(2025, 1, 1): "1er janvier"},
        school_intervals=[],
    )

    assert local_date == date(2025, 1, 1)
    assert frame.loc[frame["date_local"].eq(local_date), "is_public_holiday"].item() is True


def test_archived_2016_intervals_are_version_controlled() -> None:
    config = CalendarConfig.from_yaml()
    matching = {
        (interval.zone, interval.start, interval.end_exclusive)
        for interval in config.archive_intervals
        if interval.name == "Vacances d'Hiver" and interval.start.year == 2016
    }

    assert matching == {
        ("Zone A", date(2016, 2, 13), date(2016, 2, 29)),
        ("Zone B", date(2016, 2, 6), date(2016, 2, 22)),
        ("Zone C", date(2016, 2, 20), date(2016, 3, 7)),
    }
