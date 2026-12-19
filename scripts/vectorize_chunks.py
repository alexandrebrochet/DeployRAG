
"""
RagLLM - Vectorisation des chunks Open Agenda.

Chaque chunk est transforme en un vecteur normalise
avec le modele multilingual-e5-base.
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

DATA_ROOT = ROOT_DIR / os.getenv(
    "RAG_DATA_PATH",
    "data"
)

DATA_DIR = DATA_ROOT / "processed"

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

DIMENSIONS = 768

CHUNKS_FILE = DATA_DIR / "chunks.json"

OUTPUT_FILE = DATA_DIR / "chunk_embeddings.npy"

OUTPUT_IDS_FILE = DATA_DIR / "chunk_embedding_ids.json"


def load_chunks():

    with CHUNKS_FILE.open(
        "r", encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if not chunks:

        raise ValueError("Aucun chunk disponible.")

    return chunks


def load_model():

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


def vectorize_chunks(chunks, model):

    texts = [
        f"passage: {chunk['text']}"
        for chunk in chunks
    ]

    embeddings = model.embed_documents(texts)

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


def validate_embeddings(embeddings, chunks):

    expected_shape = (
        len(chunks),
        DIMENSIONS
    )

    if embeddings.shape != expected_shape:

        raise ValueError(
            f"Dimensions invalides : {embeddings.shape}"
        )

    if embeddings.dtype != np.float32:

        raise ValueError("Type de donnees invalide.")

    if not np.isfinite(embeddings).all():

        raise ValueError("Valeurs invalides detectees.")

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(norms, 1.0, atol=1e-5):

        raise ValueError("Vecteurs non normalises.")

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(ids) != len(set(ids)):

        raise ValueError("Identifiants dupliques.")


def save_embeddings(embeddings, chunks):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        OUTPUT_FILE,
        embeddings
    )

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    with OUTPUT_IDS_FILE.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            ids,
            file,
            ensure_ascii=False,
            indent=2
        )


def main():

    start = time.perf_counter()

    print("=" * 60)
    print("RagLLM - Vectorisation des chunks")
    print("=" * 60)

    chunks = load_chunks()

    print(f"Nombre de chunks : {len(chunks)}")
    print(f"Modele : {MODEL_NAME}")
    print(f"Device : {DEVICE}")
    print(f"Batch size : {BATCH_SIZE}")

    print("\nChargement du modele...")

    model = load_model()

    print("\nVectorisation des chunks...")

    embeddings = vectorize_chunks(
        chunks,
        model
    )

    print("\nValidation des embeddings...")

    validate_embeddings(
        embeddings,
        chunks
    )

    print("[OK] Dimensions")
    print("[OK] Type float32")
    print("[OK] Valeurs finies")
    print("[OK] Normalisation")
    print("[OK] Identifiants uniques")

    save_embeddings(
        embeddings,
        chunks
    )

    duration = time.perf_counter() - start

    size = OUTPUT_FILE.stat().st_size / (1024 ** 2)

    print("\n" + "=" * 60)
    print(f"Vecteurs generes : {len(embeddings)}")
    print(f"Dimensions : {embeddings.shape[1]}")
    print(f"Taille : {size:.2f} Mio")
    print(f"Temps total : {duration:.2f} secondes")
    print("[SUCCESS] Vectorisation terminee")
    print("=" * 60)


if __name__ == "__main__":

    main()
