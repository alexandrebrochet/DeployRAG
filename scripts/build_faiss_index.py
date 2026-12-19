
"""
RagLLM - Construction de l'index vectoriel FAISS.

Execution :
    python scripts/build_faiss_index.py
"""

import json
import os
import time

from pathlib import Path

import faiss
import numpy as np

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

DATA_ROOT = ROOT_DIR / os.getenv(
    "RAG_DATA_PATH",
    "data"
)

DATA_DIR = DATA_ROOT / "processed"

INDEX_DIR = ROOT_DIR / os.getenv(
    "FAISS_INDEX_PATH",
    "vectorstore/faiss"
)

EVENTS_FILE = DATA_DIR / "events.json"
CHUNKS_FILE = DATA_DIR / "chunks.json"

EMBEDDINGS_FILE = DATA_DIR / "chunk_embeddings.npy"
IDS_FILE = DATA_DIR / "chunk_embedding_ids.json"

INDEX_FILE = INDEX_DIR / "index.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_data():

    events = load_json(EVENTS_FILE)
    chunks = load_json(CHUNKS_FILE)
    ids = load_json(IDS_FILE)

    embeddings = np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False
    )

    return events, chunks, ids, embeddings


def validate_data(events, chunks, ids, embeddings):

    if not events or not chunks:
        raise ValueError("Donnees absentes.")

    if embeddings.shape != (len(chunks), 768):
        raise ValueError("Dimensions invalides.")

    if embeddings.dtype != np.float32:
        raise ValueError("Type des vecteurs invalide.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Vecteurs invalides.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Vecteurs non normalises.")

    expected_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if ids != expected_ids:
        raise ValueError(
            "Correspondance chunks / vecteurs invalide."
        )

    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants dupliques.")

    event_ids = {
        event["id"]
        for event in events
    }

    chunk_event_ids = {
        chunk["event_id"]
        for chunk in chunks
    }

    if event_ids != chunk_event_ids:
        raise ValueError(
            "Certains evenements sont absents."
        )

    print("[OK] Dimensions des vecteurs")
    print("[OK] Vecteurs normalises et valides")
    print("[OK] Correspondance des identifiants")
    print("[OK] Identifiants uniques")
    print("[OK] Tous les evenements sont representes")


def build_index(embeddings):

    dimensions = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimensions)

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32
    )

    index.add(embeddings)

    if index.ntotal != len(embeddings):
        raise ValueError(
            "Nombre de vecteurs indexes incorrect."
        )

    return index


def save_index(index, chunks):

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    with METADATA_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )


def validate_saved_index(chunks, embeddings):

    index = faiss.read_index(
        str(INDEX_FILE)
    )

    metadata = load_json(METADATA_FILE)

    if index.ntotal != len(chunks):
        raise ValueError(
            "Index sauvegarde incomplet."
        )

    if index.d != embeddings.shape[1]:
        raise ValueError(
            "Dimensions de l'index incorrectes."
        )

    if metadata != chunks:
        raise ValueError(
            "Metadonnees incorrectes."
        )

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError(
            "Metrique FAISS incorrecte."
        )

    print("[OK] Rechargement de l'index")
    print("[OK] Nombre de vecteurs indexes")
    print("[OK] Dimensions de l'index")
    print("[OK] Metadonnees sauvegardees")
    print("[OK] Metrique de similarite")

    # Test technique avec un vecteur deja indexe

    query = embeddings[0:1]

    scores, positions = index.search(
        query,
        1
    )

    if not np.isclose(
        scores[0][0],
        1.0,
        atol=1e-5
    ):
        raise ValueError(
            "Test de similarite invalide."
        )

    print("[OK] Test technique de similarite")

    return index


def main():

    start = time.perf_counter()

    print("=" * 60)
    print("RagLLM - Construction de l'index FAISS")
    print("=" * 60)

    print("\nChargement des donnees...")

    events, chunks, ids, embeddings = load_data()

    print(f"\nEvenements : {len(events)}")
    print(f"Chunks : {len(chunks)}")
    print(f"Vecteurs : {len(embeddings)}")
    print(f"Dimensions : {embeddings.shape[1]}")

    print("\n--- Validation des donnees ---")

    validate_data(
        events,
        chunks,
        ids,
        embeddings
    )

    print("\nConstruction de l'index FAISS...")

    index_start = time.perf_counter()

    index = build_index(embeddings)

    index_duration = (
        time.perf_counter() - index_start
    )

    print("\n--- Caracteristiques de l'index ---")

    print("Type : IndexFlatIP")
    print("Similarite : Cosinus")
    print(f"Vecteurs indexes : {index.ntotal}")
    print(f"Dimensions : {index.d}")
    print(f"Index entraine : {index.is_trained}")

    print(
        f"Temps de construction : "
        f"{index_duration:.4f} secondes"
    )

    print("\nSauvegarde de l'index...")

    save_index(index, chunks)

    print("\n--- Validation de la sauvegarde ---")

    validate_saved_index(
        chunks,
        embeddings
    )

    print("\n--- Fichiers generes ---")

    print(f"Index : {INDEX_FILE}")

    print(
        f"Taille index : "
        f"{INDEX_FILE.stat().st_size / 1024**2:.2f} Mio"
    )

    print(f"Metadonnees : {METADATA_FILE}")

    print(
        f"Taille metadonnees : "
        f"{METADATA_FILE.stat().st_size / 1024**2:.2f} Mio"
    )

    print(
        f"\nTemps total : "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] Index FAISS construit")
    print("=" * 60)


if __name__ == "__main__":
    main()
