"""
RagLLM - Preparation d'un echantillon pour l'evaluation du RAG.

Extraction d'evenements reels issus du jeu de donnees
Open Agenda pretraite.
"""

import json
import random

from pathlib import Path
from datetime import datetime
from collections import Counter
from zoneinfo import ZoneInfo


ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT_DIR / "data/processed/events.json"
OUTPUT_FILE = ROOT_DIR / "data/evaluation/events_sample.json"

PARIS_TZ = ZoneInfo("Europe/Paris")

RANDOM_SEED = 42

DEPARTMENTS = [
    "Ardennes",
    "Aube",
    "Marne",
    "Haute-Marne",
    "Meurthe-et-Moselle",
    "Meuse",
    "Moselle",
    "Bas-Rhin",
    "Haut-Rhin",
    "Vosges"
]

THEMES = {
    "concert": ["concert", "musique", "jazz", "rap"],
    "exposition": ["exposition", "musee", "galerie"],
    "sport": ["sport", "randonnee", "course"],
    "theatre": ["theatre", "spectacle", "comedie"],
    "enfants": ["enfant", "famille", "jeune public"]
}


def normalize(value):

    import unicodedata

    value = str(value or "").casefold()

    return "".join(
        char for char in unicodedata.normalize("NFKD", value)
        if not unicodedata.combining(char)
    )


def load_events():

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def prepare_sample(events):

    rng = random.Random(RANDOM_SEED)

    now = datetime.now(PARIS_TZ)

    past_events = []
    upcoming_events = []
    cancelled_events = []

    for event in events:

        if not all(
            event.get(field)
            for field in [
                "id",
                "title",
                "description",
                "city",
                "start_date",
                "end_date",
                "url"
            ]
        ):
            continue

        try:
            end_date = datetime.fromisoformat(
                event["end_date"]
            )
        except (ValueError, TypeError):
            continue

        if event.get("date_to_verify"):
            continue

        if normalize(event.get("status")) == "annule":
            cancelled_events.append(event)

        elif end_date >= now:
            upcoming_events.append(event)

        else:
            past_events.append(event)

    selected = {}

    def add_sample(candidates, count):

        available = [
            event for event in candidates
            if event["id"] not in selected
        ]

        sample = rng.sample(
            available,
            min(count, len(available))
        )

        for event in sample:
            selected[event["id"]] = event

    # 1. Couverture geographique : 100 evenements maximum.

    for department in DEPARTMENTS:

        department_past = [
            event for event in past_events
            if event.get("department") == department
        ]

        department_upcoming = [
            event for event in upcoming_events
            if event.get("department") == department
        ]

        add_sample(department_past, 5)
        add_sample(department_upcoming, 5)

    # 2. Couverture thematique : 45 evenements maximum.

    for theme, keywords in THEMES.items():

        def matches_theme(event):

            text = normalize(
                event.get("text", "")
            )

            return any(
                keyword in text
                for keyword in keywords
            )

        thematic_past = [
            event for event in past_events
            if matches_theme(event)
        ]

        thematic_upcoming = [
            event for event in upcoming_events
            if matches_theme(event)
        ]

        add_sample(thematic_past, 4)
        add_sample(thematic_upcoming, 5)

    # 3. Evenements annules : 5 maximum.

    add_sample(cancelled_events, 5)

    return list(selected.values())


def save_sample(sample):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fields = [
        "id",
        "title",
        "description",
        "long_description",
        "keywords",
        "conditions",
        "start_date",
        "end_date",
        "timings",
        "location_name",
        "address",
        "city",
        "postal_code",
        "department",
        "region",
        "status",
        "url"
    ]

    simplified_sample = [
        {
            field: event.get(field)
            for field in fields
        }
        for event in sample
    ]

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:

        json.dump(
            simplified_sample,
            file,
            ensure_ascii=False,
            indent=2
        )


def main():

    print("=" * 60)
    print("RagLLM - Preparation de l'echantillon d'evaluation")
    print("=" * 60)

    events = load_events()

    print(f"\nEvenements disponibles : {len(events)}")

    sample = prepare_sample(events)

    save_sample(sample)

    print(f"Evenements selectionnes : {len(sample)}")

    print("\nRepartition par departement :")

    departments = Counter(
        event.get("department")
        for event in sample
    )

    for department, count in sorted(departments.items()):
        print(f"  {department} : {count}")

    print("\nRepartition par statut :")

    statuses = Counter(
        event.get("status")
        for event in sample
    )

    for status, count in statuses.items():
        print(f"  {status} : {count}")

    now = datetime.now(PARIS_TZ)

    upcoming = sum(
        datetime.fromisoformat(event["end_date"]) >= now
        for event in sample
    )

    print("\nRepartition temporelle :")
    print(f"  Evenements passes : {len(sample) - upcoming}")
    print(f"  Evenements a venir ou en cours : {upcoming}")

    size_kb = OUTPUT_FILE.stat().st_size / 1024

    print(f"\nFichier genere : {OUTPUT_FILE}")
    print(f"Taille du fichier : {size_kb:.2f} Ko")

    print("\nPreparation terminee avec succes.")


if __name__ == "__main__":
    main()