
"""
RagLLM - Puls-Events

Vectorisation des evenements Open Agenda
avec le modele multilingual-e5-base.

Execution :
    python scripts/vectorize_events.py
"""

import json
import os
import time

from pathlib import Path

import numpy as np

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")


MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base"
)

DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)

BATCH_SIZE = int(
    os.getenv("EMBEDDING_BATCH_SIZE", "32")
)


INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "events.json"
)

OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "embeddings.npy"
)

IDS_FILE = (
    ROOT_DIR / "data" / "processed" / "embedding_ids.json"
)


def load_events():
    """Chargement des evenements nettoyes."""

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        events = json.load(file)

    if not events:
        raise ValueError("Aucun evenement disponible.")

    return events


def load_model():
    """Chargement du modele d'embedding."""

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={
            "device": DEVICE
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": BATCH_SIZE
        },
        show_progress=True
    )


def vectorize_events(events, model):
    """Transformation des textes en vecteurs."""

    texts = [
        f"passage: {event['text']}"
        for event in events
    ]

    embeddings = model.embed_documents(texts)

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


def validate_embeddings(embeddings, events):
    """Verification des vecteurs generes."""

    if embeddings.ndim != 2:
        raise ValueError(
            "La matrice des embeddings doit avoir 2 dimensions."
        )

    if len(embeddings) != len(events):
        raise ValueError(
            "Le nombre de vecteurs ne correspond pas "
            "au nombre d'evenements."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Les vecteurs contiennent des valeurs invalides."
        )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=1e-5
    ):
        raise ValueError(
            "Les vecteurs ne sont pas normalises."
        )

    print("[OK] Nombre de vecteurs conforme")
    print("[OK] Aucune valeur NaN ou infinie")
    print("[OK] Vecteurs normalises")


def save_embeddings(embeddings, events):
    """Sauvegarde des vecteurs et de leurs identifiants."""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        OUTPUT_FILE,
        embeddings
    )

    ids = [
        event["id"]
        for event in events
    ]

    with IDS_FILE.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            ids,
            file,
            ensure_ascii=False,
            indent=2
        )


def main():

    print("=" * 60)
    print("RagLLM - Vectorisation Open Agenda")
    print("=" * 60)

    start = time.perf_counter()

    events = load_events()

    print(f"\nEvenements : {len(events)}")
    print(f"Modele : {MODEL_NAME}")
    print(f"Materiel : {DEVICE}")
    print(f"Taille des lots : {BATCH_SIZE}")

    print("\nChargement du modele...")

    model = load_model()

    print("\nGeneration des embeddings...")

    embedding_start = time.perf_counter()

    embeddings = vectorize_events(
        events,
        model
    )

    embedding_time = (
        time.perf_counter() - embedding_start
    )

    print("\n--- Caracteristiques des embeddings ---")

    print(f"Nombre de vecteurs : {embeddings.shape[0]}")
    print(f"Dimensions : {embeddings.shape[1]}")
    print(f"Type : {embeddings.dtype}")

    print("\n--- Validation ---")

    validate_embeddings(
        embeddings,
        events
    )

    save_embeddings(
        embeddings,
        events
    )

    print("\n--- Fichiers generes ---")

    print(f"Vecteurs : {OUTPUT_FILE}")
    print(f"Identifiants : {IDS_FILE}")

    print(
        f"Taille des vecteurs : "
        f"{OUTPUT_FILE.stat().st_size / 1024**2:.2f} Mio"
    )

    print("\n--- Performances ---")

    print(
        f"Temps de vectorisation : "
        f"{embedding_time:.2f} secondes"
    )

    print(
        f"Evenements par seconde : "
        f"{len(events) / embedding_time:.2f}"
    )

    print(
        f"Temps total : "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] Vectorisation terminee")
    print("=" * 60)


if __name__ == "__main__":
    main()
