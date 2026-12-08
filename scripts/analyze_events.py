
"""
RagLLM - Puls-Events

Analyse exploratoire des donnees Open Agenda
avant preprocessing.
"""

from pathlib import Path

import pandas as pd
import json

ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT_DIR / "data" / "raw" / "events.json"


def main():

    print("=" * 60)
    print("RagLLM - Analyse des donnees Open Agenda")
    print("=" * 60)

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        df = pd.DataFrame(json.load(file))

    df["uid"] = df["uid"].astype("string")

    print("\n--- Dimensions du jeu de donnees ---")
    print(f"Nombre d'evenements : {len(df)}")
    print(f"Nombre de colonnes : {len(df.columns)}")

    print("\n--- Colonnes disponibles ---")
    print(df.columns.tolist())

    print("\n--- Valeurs manquantes ---")

    missing = pd.DataFrame({
        "nombre": df.isna().sum(),
        "pourcentage": (
            df.isna().mean() * 100
        ).round(2)
    })

    print(
        missing[missing["nombre"] > 0]
        .sort_values("pourcentage", ascending=False)
        .to_string()
    )

    print("\n--- Doublons ---")

    print(
        f"Identifiants dupliques : "
        f"{df['uid'].duplicated().sum()}"
    )

    print("\n--- Repartition par region ---")

    print(
        df["location_region"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n--- Repartition par departement ---")

    print(
        df["location_department"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n--- Top 15 des villes ---")

    print(
        df["location_city"]
        .value_counts(dropna=False)
        .head(15)
        .to_string()
    )

    print("\n--- Repartition temporelle ---")

    start_dates = pd.to_datetime(
        df["firstdate_begin"],
        errors="coerce",
        utc=True
    )

    end_dates = pd.to_datetime(
        df["lastdate_end"],
        errors="coerce",
        utc=True
    )

    print(f"Premiere date : {start_dates.min()}")
    print(f"Derniere date : {end_dates.max()}")

    print(
        f"Dates de debut absentes ou invalides : "
        f"{start_dates.isna().sum()}"
    )

    print(
        f"Dates de fin absentes ou invalides : "
        f"{end_dates.isna().sum()}"
    )

    print(
        f"Dates de fin anterieures au debut : "
        f"{(end_dates < start_dates).sum()}"
    )

    print("\n--- Nombre d'evenements par annee de fin ---")

    print(
        end_dates.dt.year
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\n--- Evenements historiques et futurs ---")

    today = pd.Timestamp.now(
        tz="Europe/Paris"
    ).normalize().tz_convert("UTC")

    print(
        f"Evenements historiques : "
        f"{(end_dates < today).sum()}"
    )

    print(
        f"Evenements a venir ou en cours : "
        f"{(end_dates >= today).sum()}"
    )

    print("\n--- Description des evenements ---")

    print(
        f"Descriptions courtes manquantes : "
        f"{df['description_fr'].isna().sum()}"
    )

    print(
        f"Descriptions longues manquantes : "
        f"{df['longdescription_fr'].isna().sum()}"
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] Analyse terminee")
    print("=" * 60)


if __name__ == "__main__":
    main()
