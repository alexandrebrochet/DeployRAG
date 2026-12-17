"""RagLLM - Tests unitaires du filtrage Open Agenda."""
from datetime import datetime

import pytest

from src.filters import (
    PARIS_TZ, SearchFilters, normalize_text, extract_locations,
    extract_temporal_filters, extract_filters, matches_filters,
)

NOW = datetime(2026, 12, 10, 13, 30, tzinfo=PARIS_TZ)
CITIES = ["Nancy", "Metz", "Strasbourg", "Épinal", "Grand", "Vandœuvre-lès-Nancy"]
DEPARTMENTS = ["Meurthe-et-Moselle", "Moselle", "Bas-Rhin", "Vosges", "Marne", "Haute-Marne", "Grand Est"]


def local_date(value):
    return datetime.fromisoformat(value).replace(tzinfo=PARIS_TZ)


@pytest.mark.parametrize("value,expected", [
    ("ÉPINAL", "epinal"),
    ("Vandœuvre-lès-Nancy", "vandoeuvre les nancy"),
    ("  Meurthe-et-Moselle ! ", "meurthe et moselle"),
    ("Aujourd’hui", "aujourd hui"),
    ("Æ", "ae"),
    ("", ""),
])
def test_normalize_text(value, expected):
    assert normalize_text(value) == expected


@pytest.mark.parametrize("question,cities,departments", [
    ("Concert à Nancy", ["nancy"], []),
    ("Sorties à Épinal", ["epinal"], []),
    ("Nancy ou Metz", ["nancy", "metz"], []),
    ("Randonnées dans les Vosges", [], ["vosges"]),
    ("Sorties en Haute-Marne", [], ["haute marne"]),
    ("Concert à Vandœuvre-lès-Nancy", ["vandoeuvre les nancy"], []),
    ("Sorties dans le Grand Est", [], []),
    ("Nancy en Meurthe-et-Moselle", ["nancy"], ["meurthe et moselle"]),
    ("Concert à Marseille", [], []),
    ("Nancy et Nancy", ["nancy"], []),
])
def test_extract_locations(question, cities, departments):
    result = extract_locations(question, CITIES, DEPARTMENTS)
    assert result.cities == cities
    assert result.departments == departments


@pytest.mark.parametrize("question,start,end", [
    ("Aujourd'hui", "2026-12-10", "2026-12-11"),
    ("Demain", "2026-12-11", "2026-12-12"),
    ("Après-demain", "2026-12-12", "2026-12-13"),
    ("Ce week-end", "2026-12-12", "2026-12-14"),
    ("Cette semaine", "2026-12-07", "2026-12-14"),
    ("La semaine prochaine", "2026-12-14", "2026-12-21"),
    ("Ce mois-ci", "2026-12-01", "2027-01-01"),
    ("Le mois prochain", "2027-01-01", "2027-02-01"),
    ("Le 18 mars 2027", "2027-03-18", "2027-03-19"),
    ("En octobre 2026", "2026-10-01", "2026-11-01"),
    ("En 2027", "2027-01-01", "2028-01-01"),
])
def test_extract_temporal_period(question, start, end):
    result = extract_temporal_filters(question, SearchFilters(), NOW)
    assert result.temporal_mode == "period"
    assert result.date_from == local_date(start)
    assert result.date_to == local_date(end)


def test_default_upcoming():
    result = extract_temporal_filters("Concerts", SearchFilters(), NOW)
    assert result.temporal_mode == "upcoming"
    assert result.date_from == NOW
    assert result.date_to is None


@pytest.mark.parametrize("question", ["Concerts passés", "Quels concerts ont eu lieu ?", "Historique"])
def test_extract_past(question):
    result = extract_temporal_filters(question, SearchFilters(), NOW)
    assert result.temporal_mode == "past"
    assert result.date_from is None
    assert result.date_to == NOW


def test_extract_combined_filters():
    result = extract_filters("Concert à Nancy le 18 mars 2027", CITIES, DEPARTMENTS, NOW)
    assert result.cities == ["nancy"]
    assert result.temporal_mode == "period"
    assert result.date_from == local_date("2027-03-18")
    assert result.date_to == local_date("2027-03-19")


@pytest.fixture
def event():
    return {"city": "Nancy", "department": "Meurthe-et-Moselle", "status": "Programmé",
            "start_date": "2026-12-12T09:00:00+00:00", "end_date": "2026-12-12T12:00:00+00:00"}


@pytest.mark.parametrize("question,expected", [
    ("Concert à Nancy", True),
    ("Concert à Metz", False),
    ("Concert en Meurthe-et-Moselle", True),
    ("Concert dans les Vosges", False),
    ("Concert à Nancy dans les Vosges", False),
    ("Concert à Nancy ce week-end", True),
    ("Concert à Nancy demain", False),
    ("Concerts passés à Nancy", False),
])
def test_matches_filters(event, question, expected):
    filters = extract_filters(question, CITIES, DEPARTMENTS, NOW)
    assert matches_filters(event, filters) is expected


@pytest.mark.parametrize("field,value", [
    ("status", "Annulé"),
    ("start_date", "date invalide"),
    ("end_date", None),
    ("end_date", "2026-12-11T12:00:00+00:00"),
])
def test_reject_invalid_event(event, field, value):
    event[field] = value
    filters = extract_filters("Concert", CITIES, DEPARTMENTS, NOW)
    assert not matches_filters(event, filters)


def test_missing_date(event):
    del event["start_date"]
    assert not matches_filters(event, SearchFilters(date_from=NOW))


@pytest.mark.parametrize("start,end,expected", [
    ("2026-12-10T10:00:00+00:00", "2026-12-10T14:00:00+00:00", True),
    ("2026-12-10T10:00:00+00:00", "2026-12-10T12:30:00+00:00", False),
    ("2026-12-09T10:00:00+00:00", "2026-12-09T12:00:00+00:00", False),
])
def test_upcoming_boundaries(event, start, end, expected):
    event.update(start_date=start, end_date=end)
    assert matches_filters(event, SearchFilters(date_from=NOW)) is expected


def test_past_event(event):
    event.update(start_date="2026-12-09T10:00:00+00:00", end_date="2026-12-09T12:00:00+00:00")
    assert matches_filters(event, SearchFilters(temporal_mode="past", date_to=NOW))


@pytest.mark.parametrize("start,end,expected", [
    ("2026-12-11T20:00:00+00:00", "2026-12-12T02:00:00+00:00", True),
    ("2026-12-11T20:00:00+00:00", "2026-12-11T23:00:00+00:00", False),
    ("2026-12-13T23:00:00+00:00", "2026-12-14T02:00:00+00:00", False),
])
def test_period_boundaries(event, start, end, expected):
    event.update(start_date=start, end_date=end)
    filters = extract_filters("Ce week-end", CITIES, DEPARTMENTS, NOW)
    assert matches_filters(event, filters) is expected
