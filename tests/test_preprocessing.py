
"""
Tests unitaires du preprocessing Open Agenda.

Execution :
    python -m pytest tests/test_preprocessing.py -v
"""

import pytest
import json
from pathlib import Path

import pandas as pd

from scripts.preprocess_events import (
    clean_text,
    clean_keywords,
    parse_timings,
    parse_status,
    normalize_department,
    build_text,
)


def test_clean_text_html():

    assert clean_text(
        "<p>Concert de <strong>jazz</strong></p>"
    ) == "Concert de jazz"


def test_clean_text_spaces():

    assert clean_text(
        "  Concert   de jazz \n "
    ) == "Concert de jazz"


@pytest.mark.parametrize("value", [None, "", 123])
def test_clean_text_missing(value):

    assert clean_text(value) == ""


def test_clean_text_script():

    assert clean_text(
        "<p>Concert</p><script>alert(1)</script>"
    ) == "Concert"


def test_clean_keywords():

    assert clean_keywords(
        ["jazz", "musique", "jazz", "", None]
    ) == ["jazz", "musique"]


def test_clean_keywords_missing():

    assert clean_keywords(None) == []


def test_parse_timings():

    value = (
        '[{"begin": "2026-12-15T19:00:00+01:00",'
        '"end": "2026-12-15T21:00:00+01:00"}]'
    )

    result = parse_timings(value)

    assert len(result) == 1

    assert result[0]["begin"] == (
        "2026-12-15T19:00:00+01:00"
    )


def test_parse_timings_invalid():

    assert parse_timings("invalid JSON") == []


def test_parse_status():

    value = (
        '{"id": 1, "label": {"fr": "Programmé"}}'
    )

    assert parse_status(value) == "Programmé"


def test_parse_status_missing():

    assert parse_status(None) == ""


@pytest.mark.parametrize(
    "department, postal_code, expected",
    [
        ("vosges", "88000", "Vosges"),
        ("Moselle", "57000", "Moselle"),
        ("Grand Est", "54000", "Meurthe-et-Moselle"),
        (
            "Collectivité européenne d'Alsace",
            "67000",
            "Bas-Rhin"
        ),
        (
            "European Collectivity of Alsace",
            "68000",
            "Haut-Rhin"
        ),
        ("Grand Est", "", "Grand Est"),
    ]
)
def test_normalize_department(
    department,
    postal_code,
    expected
):

    assert normalize_department(
        department,
        postal_code
    ) == expected


def test_build_text():

    event = {
        "title": "Concert de jazz",
        "description": "Concert musical",
        "long_description": "",
        "keywords": ["jazz", "musique"],
        "location_name": "Salle de concert",
        "address": "",
        "city": "Nancy",
        "postal_code": "54000",
        "department": "Meurthe-et-Moselle",
        "region": "Grand Est",
        "start_date": "2026-12-15T19:00:00+00:00",
        "end_date": "2026-12-15T21:00:00+00:00",
        "conditions": "Gratuit",
        "status": "Programmé",
    }

    text = build_text(event)

    assert "Titre : Concert de jazz" in text
    assert "Ville : Nancy" in text
    assert "Region : Grand Est" in text
    assert "Conditions : Gratuit" in text
    assert "Mots-cles : jazz, musique" in text
    assert "Description detaillee :" not in text

ROOT_DIR = Path(__file__).resolve().parents[1]

PROCESSED_FILE = (
    ROOT_DIR / "data" / "processed" / "events.json"
)


@pytest.fixture(scope="module")
def events():

    assert PROCESSED_FILE.exists(), (
        "Le fichier des donnees nettoyees est absent."
    )

    with PROCESSED_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        return pd.DataFrame(json.load(file))


def test_dataset_not_empty(events):

    assert len(events) > 0


def test_dataset_unique_ids(events):

    assert events["id"].is_unique


def test_dataset_valid_ids(events):

    assert events["id"].notna().all()
    assert events["id"].str.strip().ne("").all()


def test_dataset_valid_titles(events):

    assert events["title"].notna().all()
    assert events["title"].str.strip().ne("").all()


def test_dataset_valid_texts(events):

    assert events["text"].notna().all()
    assert events["text"].str.strip().ne("").all()


def test_dataset_region(events):

    assert events["region"].eq("Grand Est").all()


def test_dataset_valid_dates(events):

    start = pd.to_datetime(
        events["start_date"],
        utc=True,
        errors="coerce"
    )

    end = pd.to_datetime(
        events["end_date"],
        utc=True,
        errors="coerce"
    )

    assert start.notna().all()
    assert end.notna().all()
    assert (end >= start).all()


def test_dataset_temporal_anomalies(events):

    start = pd.to_datetime(
        events["start_date"],
        utc=True
    )

    end = pd.to_datetime(
        events["end_date"],
        utc=True
    )

    assert not (start.dt.year == 2503).any()

    invalid_dates = (
        (start == pd.Timestamp("2032-01-01T01:00:00Z"))
        &
        (end == pd.Timestamp("2032-01-01T03:00:00Z"))
    )

    assert not invalid_dates.any()