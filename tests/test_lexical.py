"""RagLLM - Tests unitaires de la recherche lexicale."""

import pytest

from src.filters import SearchFilters
from src.lexical import (
    LEXICAL_WEIGHT,
    normalize_word,
    extract_keywords,
    lexical_score,
    hybrid_score,
)


@pytest.mark.parametrize("word, expected", [
    ("concerts", "concert"),
    ("concert", "concert"),
    ("expositions", "exposition"),
    ("randonnees", "randonnee"),
    ("jazz", "jazz"),
    ("arts", "arts"),
    ("", ""),
])
def test_normalize_word(word, expected):
    assert normalize_word(word) == expected


@pytest.mark.parametrize("question, cities, departments, expected", [
    ("Quels concerts sont prévus prochainement à Nancy ?", ["nancy"], [], ["concert"]),
    ("Quels concerts ont eu lieu à Nancy ?", ["nancy"], [], ["concert"]),
    ("Expositions à Strasbourg en octobre 2026", ["strasbourg"], [], ["exposition"]),
    ("Des randonnées dans les Vosges", [], ["vosges"], ["randonnee"]),
    ("Que faire le 18 mars 2027 à Nancy ?", ["nancy"], [], []),
    ("Que faire ce week-end à Nancy ?", ["nancy"], [], []),
    ("Quels événements sont prévus dans le Grand Est ?", [], [], []),
    ("Je cherche un concert de jazz à Metz", ["metz"], [], ["concert", "jazz"]),
    ("Spectacles de théâtre à Reims", ["reims"], [], ["spectacle", "theatre"]),
    ("Quelles activités pour les enfants à Strasbourg ?", ["strasbourg"], [], ["enfant"]),
    ("Concert concerts CONCERT", [], [], ["concert"]),
    ("Concerts à Nancy et Metz", ["nancy", "metz"], [], ["concert"]),
    ("Expositions en Haute-Marne", [], ["haute marne"], ["exposition"]),
    ("Concerts à Vandœuvre-lès-Nancy", ["vandoeuvre les nancy"], [], ["concert"]),
    ("DJ 2027 abc123 jazz", [], [], ["jazz"]),
    ("", [], [], []),
])
def test_extract_keywords(question, cities, departments, expected):
    filters = SearchFilters(cities=cities, departments=departments)
    assert extract_keywords(question, filters) == expected


@pytest.mark.parametrize("text, keywords, expected", [
    ("Concert de jazz", ["concert", "jazz"], 1.0),
    ("Concert de rap", ["concert", "jazz"], 0.5),
    ("Exposition de peinture", ["concert", "jazz"], 0.0),
    ("Concerts et RANDONNÉES", ["concert", "randonnee"], 1.0),
    ("Concert concert concerts", ["concert", "jazz"], 0.5),
    ("Concertation", ["concert"], 0.0),
    ("Concert de jazz", [], 0.0),
    ("", ["concert"], 0.0),
    ("Concert de jazz", ["concert", "jazz", "rap"], 2 / 3),
])
def test_lexical_score(text, keywords, expected):
    score = lexical_score(text, keywords)
    assert score == pytest.approx(expected)
    assert 0.0 <= score <= 1.0


def test_default_lexical_weight():
    assert LEXICAL_WEIGHT == pytest.approx(0.10)


@pytest.mark.parametrize("semantic, lexical, expected", [
    (0.7636, 1.0, 0.8636),
    (0.8280, 0.0, 0.8280),
    (0.8, 0.5, 0.85),
    (1.0, 1.0, 1.1),
])
def test_hybrid_score(semantic, lexical, expected):
    assert hybrid_score(semantic, lexical) == pytest.approx(expected)


@pytest.mark.parametrize("weight, expected", [(0.0, 0.8), (0.05, 0.85), (0.15, 0.95)])
def test_hybrid_custom_weight(weight, expected):
    assert hybrid_score(0.8, 1.0, weight) == pytest.approx(expected)


def test_hybrid_ranking_sniper():
    # Scores observes lors de la comparaison a Nancy (arrondis).
    sniper = hybrid_score(0.7636, 1.0)
    other = hybrid_score(0.8280, 0.0)
    assert sniper > other
