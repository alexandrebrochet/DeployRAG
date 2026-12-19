
"""
RagLLM - Puls-Events

Nettoyage et structuration des evenements Open Agenda.

Execution :
    python scripts/preprocess_events.py
"""

import json
import re
import os

from pathlib import Path

import pandas as pd

from bs4 import BeautifulSoup
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

REGION = os.getenv("OPENAGENDA_REGION", "Grand Est")

DATA_ROOT = ROOT_DIR / os.getenv(
    "RAG_DATA_PATH",
    "data"
)

INPUT_FILE = DATA_ROOT / "raw" / "events.json"
OUTPUT_FILE = DATA_ROOT / "processed" / "events.json"


# Correspondance des colonnes Open Agenda
COLUMNS = {
    "uid": "id",
    "title_fr": "title",
    "description_fr": "description",
    "longdescription_fr": "long_description",
    "keywords_fr": "keywords",
    "conditions_fr": "conditions",
    "firstdate_begin": "start_date",
    "lastdate_end": "end_date",
    "timings": "timings",
    "location_name": "location_name",
    "location_address": "address",
    "location_city": "city",
    "location_postalcode": "postal_code",
    "location_department": "department",
    "location_region": "region",
    "canonicalurl": "url",
    "status": "status",
}


DEPARTMENTS = {
    "08": "Ardennes",
    "10": "Aube",
    "51": "Marne",
    "52": "Haute-Marne",
    "54": "Meurthe-et-Moselle",
    "55": "Meuse",
    "57": "Moselle",
    "67": "Bas-Rhin",
    "68": "Haut-Rhin",
    "88": "Vosges",
}


def clean_text(value):
    """Suppression du HTML et des espaces superflus."""

    if not isinstance(value, str):
        return ""

    if "<" in value and ">" in value:
        soup = BeautifulSoup(value, "html.parser")

        for tag in soup(["script", "style"]):
            tag.decompose()

        value = soup.get_text(separator=" ")

    return re.sub(r"\s+", " ", value).strip()


def clean_keywords(value):
    """Normalisation des mots-cles."""

    if not isinstance(value, list):
        return []

    keywords = [clean_text(item) for item in value]

    return list(dict.fromkeys(
        item for item in keywords if item
    ))


def parse_timings(value):
    """Conversion des horaires JSON en liste."""

    if isinstance(value, list):
        return value

    if isinstance(value, str):
        try:
            result = json.loads(value)

            if isinstance(result, list):
                return result

        except json.JSONDecodeError:
            pass

    return []


def parse_status(value):
    """Extraction du statut en francais."""

    if isinstance(value, str):
        try:
            value = json.loads(value)

        except json.JSONDecodeError:
            return clean_text(value)

    if isinstance(value, dict):
        labels = value.get("label", {})

        if isinstance(labels, dict):
            return clean_text(labels.get("fr", ""))

    return ""


def normalize_department(department, postal_code):
    """Normalisation du nom du departement."""

    department = clean_text(department)
    postal_code = clean_text(postal_code)

    # Correction de la casse
    for name in DEPARTMENTS.values():
        if department.casefold() == name.casefold():
            return name

    # Identification par code postal
    if re.fullmatch(r"\d{5}", postal_code):
        return DEPARTMENTS.get(
            postal_code[:2],
            department
        )

    return department


def build_text(row):
    """Construction du texte destine aux embeddings."""

    fields = {
        "Titre": row["title"],
        "Description": row["description"],
        "Description detaillee": row["long_description"],
        "Mots-cles": ", ".join(row["keywords"]),
        "Lieu": row["location_name"],
        "Adresse": row["address"],
        "Ville": row["city"],
        "Code postal": row["postal_code"],
        "Departement": row["department"],
        "Region": row["region"],
        "Date de debut": row["start_date"],
        "Date de fin": row["end_date"],
        "Conditions": row["conditions"],
        "Statut": row["status"],
    }

    return "\n".join(
        f"{label} : {value}"
        for label, value in fields.items()
        if value
    )


def preprocess(df):

    # Selection et renommage des colonnes
    df = df[list(COLUMNS)].rename(
        columns=COLUMNS
    ).copy()

    # Nettoyage des champs textuels
    text_columns = [
        "id",
        "title",
        "description",
        "long_description",
        "conditions",
        "location_name",
        "address",
        "city",
        "postal_code",
        "department",
        "region",
        "url",
    ]

    for column in text_columns:
        df[column] = df[column].apply(clean_text)

    # Suppression des evenements non exploitables
    df = df[
        (df["id"] != "") &
        (df["title"] != "")
    ].copy()

    # Suppression des doublons
    df = df.drop_duplicates(
        subset=["id"]
    ).copy()

    # Normalisation des champs structures
    df["keywords"] = df["keywords"].apply(
        clean_keywords
    )

    df["timings"] = df["timings"].apply(
        parse_timings
    )

    df["status"] = df["status"].apply(
        parse_status
    )

    # Normalisation des departements
    df["department"] = df.apply(
        lambda row: normalize_department(
            row["department"],
            row["postal_code"]
        ),
        axis=1
    )

    # Conversion des dates en UTC
    for column in ["start_date", "end_date"]:
        df[column] = pd.to_datetime(
            df[column],
            errors="coerce",
            utc=True,
            format="mixed"
        )

    # Suppression des dates invalides
    df = df.dropna(
        subset=["start_date", "end_date"]
    ).copy()

    df = df[
        df["end_date"] >= df["start_date"]
    ].copy()

    # Verification du perimetre geographique
    df = df[
        df["region"] == REGION
    ].copy()

    # Verification du perimetre temporel
    date_min = (
        pd.Timestamp.now(tz="UTC").normalize()
        - pd.DateOffset(years=1)
    )

    df = df[
        df["end_date"] >= date_min
    ].copy()

    # Exclusion des anomalies temporelles identifiees

    invalid_dates = (
        (df["start_date"].dt.year == 2503)
        |
        (
            (
                df["start_date"] ==
                pd.Timestamp("2032-01-01T01:00:00Z")
            )
            &
            (
                df["end_date"] ==
                pd.Timestamp("2032-01-01T03:00:00Z")
            )
        )
    )

    print(
        f"Anomalies temporelles exclues : "
        f"{invalid_dates.sum()}"
    )

    df = df[~invalid_dates].copy()

    # Signalement des dates futures inhabituelles
    future_limit = (
        pd.Timestamp.now(tz="UTC")
        + pd.DateOffset(years=5)
    )

    df["date_to_verify"] = (
        df["end_date"] > future_limit
    )

    # Conversion des dates au format ISO 8601
    for column in ["start_date", "end_date"]:
        df[column] = df[column].apply(
            lambda value: value.isoformat()
        )

    # Construction du texte pour la vectorisation
    df["text"] = df.apply(build_text, axis=1)

    return df.reset_index(drop=True)


def main():

    print("=" * 60)
    print("RagLLM - Preprocessing Open Agenda")
    print("=" * 60)

    # Chargement des donnees brutes
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        df = pd.DataFrame(json.load(file))

    initial_count = len(df)

    print(f"\nEvenements bruts : {initial_count}")
    print(f"Colonnes initiales : {len(df.columns)}")

    # Nettoyage
    df = preprocess(df)

    final_count = len(df)

    print(f"\nEvenements conserves : {final_count}")
    print(
        f"Evenements supprimes : "
        f"{initial_count - final_count}"
    )

    print(f"Colonnes finales : {len(df.columns)}")

    print(
        f"Taux de conservation : "
        f"{final_count / initial_count * 100:.2f} %"
    )

    print("\n--- Verification des donnees ---")

    print(
        f"Doublons : "
        f"{df['id'].duplicated().sum()}"
    )

    print(
        f"Titres vides : "
        f"{(df['title'] == '').sum()}"
    )

    print(
        f"Textes vides : "
        f"{(df['text'] == '').sum()}"
    )

    print(
        f"Dates a verifier : "
        f"{df['date_to_verify'].sum()}"
    )

    print("\n--- Repartition par departement ---")

    print(
        df["department"]
        .value_counts()
        .to_string()
    )

    # Sauvegarde des donnees nettoyees
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_json(
        OUTPUT_FILE,
        orient="records",
        force_ascii=False,
        indent=2
    )

    print(f"\n[OK] Fichier : {OUTPUT_FILE}")

    print(
        f"Taille : "
        f"{OUTPUT_FILE.stat().st_size / 1024**2:.2f} Mio"
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] Preprocessing termine")
    print("=" * 60)


if __name__ == "__main__":
    main()
