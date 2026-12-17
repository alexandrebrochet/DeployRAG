
"""
RagLLM - Filtrage des metadonnees Open Agenda.

Extraction des criteres geographiques et normalisation
des valeurs utilisees pour la recherche.
"""

import re
import unicodedata
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from dataclasses import dataclass, field

PARIS_TZ = ZoneInfo("Europe/Paris")

MONTHS = {
    "janvier": 1,
    "fevrier": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12
}

VALID_DEPARTMENTS = {
    "ardennes",
    "aube",
    "marne",
    "haute marne",
    "meurthe et moselle",
    "meuse",
    "moselle",
    "bas rhin",
    "haut rhin",
    "vosges"
}

def normalize_text(value: str) -> str:
    """
    Normalise un texte pour faciliter les comparaisons.
    """

    value = value.casefold()

    value = value.replace("œ", "oe")
    value = value.replace("æ", "ae")

    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(r"[^\w]+", " ", value)

    return " ".join(value.split())


@dataclass
class SearchFilters:

    cities: list[str] = field(default_factory=list)

    departments: list[str] = field(default_factory=list)

    date_from: datetime | None = None

    date_to: datetime | None = None

    temporal_mode: str = "upcoming"

def extract_locations(
    question: str,
    cities: list[str],
    departments: list[str]
) -> SearchFilters:

    normalized_question = normalize_text(question)

    # Le Grand Est correspond au perimetre regional
    # de notre base et non a la commune de Grand.

    normalized_question = re.sub(
        r"\bgrand est\b",
        " ",
        normalized_question
    )

    matches = []

    for location_type, locations in [
        ("city", cities),
        ("department", departments)
    ]:

        for location in locations:

            normalized_location = normalize_text(location)

            if not normalized_location:
                continue

            # Ignorer les libelles qui ne correspondent pas
            # aux dix departements du Grand Est.

            if location_type == "department":
                if normalized_location not in VALID_DEPARTMENTS:
                    continue

            pattern = (
                r"\b"
                + re.escape(normalized_location)
                + r"\b"
            )

            for match in re.finditer(
                pattern, normalized_question
            ):

                matches.append({
                    "type": location_type,
                    "value": normalized_location,
                    "start": match.start(),
                    "end": match.end()
                })

    # Priorite aux noms geographiques les plus longs.
    matches.sort(
        key=lambda item: item["end"] - item["start"],
        reverse=True
    )

    selected = []

    for match in matches:

        overlapping = any(
            match["start"] < existing["end"]
            and match["end"] > existing["start"]
            for existing in selected
        )

        if not overlapping:
            selected.append(match)

    return SearchFilters(
        cities=list(dict.fromkeys(
            item["value"]
            for item in selected
            if item["type"] == "city"
        )),
        departments=list(dict.fromkeys(
            item["value"]
            for item in selected
            if item["type"] == "department"
        ))
    )


def start_of_day(value: datetime) -> datetime:
    """
    Retourne le debut de la journee.
    """

    return value.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0
    )


def next_month(value: datetime) -> datetime:
    """
    Retourne le premier jour du mois suivant.
    """

    if value.month == 12:

        return value.replace(
            year=value.year + 1,
            month=1,
            day=1
        )

    return value.replace(
        month=value.month + 1,
        day=1
    )


def extract_temporal_filters(
    question: str,
    filters: SearchFilters,
    now: datetime | None = None
) -> SearchFilters:
    """
    Extrait les criteres temporels de la question.
    Les intervalles utilisent une borne de fin exclue.
    """

    if now is None:
        now = datetime.now(PARIS_TZ)
    else:
        now = now.astimezone(PARIS_TZ)

    today = start_of_day(now)

    text = normalize_text(question)

    filters.temporal_mode = "upcoming"
    filters.date_from = now
    filters.date_to = None

    def set_period(start, end):

        filters.temporal_mode = "period"
        filters.date_from = start
        filters.date_to = end

        return filters

    # Date explicite : 18 mars 2027

    months_pattern = "|".join(MONTHS)

    match = re.search(
        rf"\b(\d{{1,2}})\s+({months_pattern})\s+(\d{{4}})\b",
        text
    )

    if match:

        day = int(match.group(1))
        month = MONTHS[match.group(2)]
        year = int(match.group(3))

        start = datetime(
            year, month, day,
            tzinfo=PARIS_TZ
        )

        return set_period(
            start,
            start + timedelta(days=1)
        )

    # Mois explicite : octobre 2026

    match = re.search(
        rf"\b({months_pattern})\s+(\d{{4}})\b",
        text
    )

    if match:

        month = MONTHS[match.group(1)]
        year = int(match.group(2))

        start = datetime(
            year, month, 1,
            tzinfo=PARIS_TZ
        )

        return set_period(
            start,
            next_month(start)
        )

    # Annee explicite : en 2027

    match = re.search(
        r"\ben\s+(\d{4})\b",
        text
    )

    if match:

        year = int(match.group(1))

        return set_period(
            datetime(year, 1, 1, tzinfo=PARIS_TZ),
            datetime(year + 1, 1, 1, tzinfo=PARIS_TZ)
        )

    # Apres-demain

    if "apres demain" in text:

        start = today + timedelta(days=2)

        return set_period(
            start,
            start + timedelta(days=1)
        )

    # Demain

    if re.search(r"\bdemain\b", text):

        start = today + timedelta(days=1)

        return set_period(
            start,
            start + timedelta(days=1)
        )

    # Aujourd'hui

    if "aujourd hui" in text:

        return set_period(
            today,
            today + timedelta(days=1)
        )

    # Ce week-end

    if "ce week end" in text:

        monday = today - timedelta(
            days=today.weekday()
        )

        saturday = monday + timedelta(days=5)

        return set_period(
            saturday,
            saturday + timedelta(days=2)
        )

    # Semaine prochaine

    if "semaine prochaine" in text:

        monday = today - timedelta(
            days=today.weekday()
        )

        start = monday + timedelta(days=7)

        return set_period(
            start,
            start + timedelta(days=7)
        )

    # Cette semaine

    if "cette semaine" in text:

        monday = today - timedelta(
            days=today.weekday()
        )

        return set_period(
            monday,
            monday + timedelta(days=7)
        )

    # Mois prochain

    if "mois prochain" in text:

        start = next_month(
            today.replace(day=1)
        )

        return set_period(
            start,
            next_month(start)
        )

    # Ce mois-ci

    if "ce mois" in text:

        start = today.replace(day=1)

        return set_period(
            start,
            next_month(start)
        )

    # Recherche historique

    past_patterns = [
        r"\bevenements passes\b",
        r"\bconcerts passes\b",
        r"\bdeja eu lieu\b",
        r"\bhistorique\b",
        r"\bont eu lieu\b",
        r"\bsont deroules\b"
    ]

    if any(
        re.search(pattern, text)
        for pattern in past_patterns
    ):

        filters.temporal_mode = "past"
        filters.date_from = None
        filters.date_to = now

    return filters


def extract_filters(
    question: str,
    cities: list[str],
    departments: list[str],
    now: datetime | None = None
) -> SearchFilters:
    """
    Combine les criteres geographiques et temporels.
    """

    filters = extract_locations(
        question,
        cities,
        departments
    )

    return extract_temporal_filters(
        question,
        filters,
        now
    )


def matches_filters(
    metadata: dict,
    filters: SearchFilters
) -> bool:
    """
    Verifie si un evenement respecte les criteres
    geographiques, temporels et de statut.
    """

    city = normalize_text(
        metadata.get("city") or ""
    )

    department = normalize_text(
        metadata.get("department") or ""
    )

    status = normalize_text(
        metadata.get("status") or ""
    )

    # Filtrage par ville

    if filters.cities:

        if city not in filters.cities:
            return False

    # Filtrage par departement

    if filters.departments:

        if department not in filters.departments:
            return False

    # Exclusion des evenements annules

    if status == "annule":
        return False

    # Lecture des dates

    try:

        start_date = datetime.fromisoformat(
            metadata["start_date"]
        ).astimezone(PARIS_TZ)

        end_date = datetime.fromisoformat(
            metadata["end_date"]
        ).astimezone(PARIS_TZ)

    except (KeyError, ValueError, TypeError):

        return False

    if end_date < start_date:
        return False

    # Evenements futurs ou en cours

    if filters.temporal_mode == "upcoming":

        if filters.date_from is not None:

            if end_date <= filters.date_from:
                return False

    # Evenements passes

    elif filters.temporal_mode == "past":

        if filters.date_to is not None:

            if end_date > filters.date_to:
                return False

    # Evenements correspondant a une periode

    elif filters.temporal_mode == "period":

        if filters.date_from is not None:

            if end_date <= filters.date_from:
                return False

        if filters.date_to is not None:

            if start_date >= filters.date_to:
                return False

    return True
