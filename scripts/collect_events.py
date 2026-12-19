
"""
RagLLM - Puls-Events

Collecte des evenements Open Agenda.

Perimetre :
- Region Grand Est
- Un an d'historique
- Evenements a venir

Execution :
    python scripts/collect_events.py
"""

import json
import os
import time

from datetime import date
from pathlib import Path

import pandas as pd
import requests

from dotenv import load_dotenv


# Configuration du projet
ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

BASE_URL = os.getenv(
    "OPENAGENDA_BASE_URL",
    "https://public.opendatasoft.com/api/explore/v2.1"
)

DATASET = os.getenv(
    "OPENAGENDA_DATASET",
    "evenements-publics-openagenda"
)

REGION = os.getenv(
    "OPENAGENDA_REGION",
    "Grand Est"
)

MAX_EVENTS = int(
    os.getenv("OPENAGENDA_MAX_EVENTS", "0")
)

DATA_ROOT = ROOT_DIR / os.getenv(
    "RAG_DATA_PATH",
    "data"
)

OUTPUT_FILE = DATA_ROOT / "raw" / "events.json"


def build_filter():
    """Construction des filtres geographique et temporel."""

    today = date.today()

    date_min = (
        pd.Timestamp(today) - pd.DateOffset(years=1)
    ).strftime("%Y-%m-%d")

    where = (
        f'location_region = "{REGION}" '
        f"AND lastdate_end >= date'{date_min}'"
    )

    return where, date_min


def collect_events(where):
    """Recuperation des evenements depuis Open Agenda."""

    url = (
        f"{BASE_URL}/catalog/datasets/"
        f"{DATASET}/exports/json"
    )

    params = {
        "where": where,
        "order_by": "lastdate_end DESC, uid ASC"
    }

    if MAX_EVENTS > 0:
        params["limit"] = MAX_EVENTS

    response = requests.get(
        url,
        params=params,
        timeout=180
    )

    response.raise_for_status()

    events = response.json()

    if not isinstance(events, list):
        raise ValueError(
            "Format JSON inattendu : une liste est attendue."
        )

    if not events:
        raise ValueError(
            "Aucun evenement ne correspond aux filtres."
        )

    return events


def save_events(events):
    """Sauvegarde des donnees brutes au format JSON."""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            events,
            file,
            ensure_ascii=False,
            indent=2
        )

    return OUTPUT_FILE.stat().st_size


def main():

    print("=" * 60)
    print("RagLLM - Collecte Open Agenda")
    print("=" * 60)

    start = time.perf_counter()

    where, date_min = build_filter()

    print(f"\nDataset : {DATASET}")
    print(f"Region : {REGION}")
    print(f"Date minimale : {date_min}")
    print("Date maximale : aucune")

    print(
        f"Limite : "
        f"{MAX_EVENTS if MAX_EVENTS > 0 else 'aucune'}"
    )

    print(f"\nFiltre : {where}")

    print("\nTelechargement des evenements...")

    events = collect_events(where)

    print(
        f"[OK] {len(events)} evenements recuperes"
    )

    file_size = save_events(events)

    print(f"[OK] Fichier : {OUTPUT_FILE}")

    print(
        f"Taille du fichier : "
        f"{file_size / (1024 ** 2):.2f} Mio"
    )

    elapsed = time.perf_counter() - start

    print(f"Temps total : {elapsed:.2f} secondes")

    print("\n" + "=" * 60)
    print("[SUCCESS] Collecte terminee")
    print("=" * 60)


if __name__ == "__main__":
    main()
