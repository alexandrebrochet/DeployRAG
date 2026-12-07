
"""
RagLLM - Puls-Events

Test du modele d'embedding multilingue
et de la recherche semantique avec FAISS.
"""

import os
import time

from pathlib import Path

import faiss
import numpy as np

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings


def main():

    root_dir = Path(__file__).resolve().parents[1]
    load_dotenv(root_dir / ".env")

    model_name = os.getenv(
        "EMBEDDING_MODEL",
        "intfloat/multilingual-e5-base"
    )

    device = os.getenv("EMBEDDING_DEVICE", "cpu")

    print("=" * 60)
    print("RagLLM - Test des embeddings")
    print("=" * 60)

    print(f"\nModele : {model_name}")
    print(f"Device : {device}")

    # Chargement du modele
    start = time.perf_counter()

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={
            "device": device
        },
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 32
        }
    )

    print(
        f"[OK] Modele charge en "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    # Evenements fictifs pour le test
    documents = [
        "Concert de jazz à Nancy avec des musiciens locaux.",
        "Exposition de peinture contemporaine à Metz.",
        "Festival de musique rock à Strasbourg.",
        "Randonnée pédestre dans les Vosges.",
        "Atelier de poterie pour enfants à Épinal.",
        "Concert de musique classique à Nancy.",
        "Tournoi de football amateur à Reims.",
        "Exposition de photographies à Colmar."
    ]

    # Vectorisation des documents
    # Le modele E5 recommande le prefixe passage:
    start = time.perf_counter()

    vectors = embeddings.embed_documents([
        f"passage: {document}"
        for document in documents
    ])

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    print(f"\nNombre de documents : {len(documents)}")
    print(f"Dimensions : {vectors.shape[1]}")

    print(
        f"Temps de vectorisation : "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    # Verification des embeddings
    assert vectors.shape == (len(documents), 768)
    assert np.isfinite(vectors).all()

    assert np.allclose(
        np.linalg.norm(vectors, axis=1),
        1.0,
        atol=1e-5
    )

    print("[OK] Dimensions et normalisation valides")

    # Creation de l'index FAISS
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    print(f"[OK] Index FAISS : {index.ntotal} vecteurs")

    # Question utilisateur
    question = "Je cherche un concert à Nancy"

    print(f"\nQuestion : {question}")

    start = time.perf_counter()

    # Le modele E5 recommande le prefixe query:
    query_vector = embeddings.embed_query(
        f"query: {question}"
    )

    query_vector = np.asarray(
        [query_vector],
        dtype=np.float32
    )

    # Recherche des 3 documents les plus proches
    scores, indices = index.search(query_vector, 3)

    elapsed = time.perf_counter() - start

    print("\nResultats de la recherche semantique :\n")

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):
        print(f"{rank}. {documents[idx]}")
        print(f"   Similarite cosinus : {score:.4f}")

    print(f"\nTemps de recherche : {elapsed:.3f} seconde(s)")

    # Verification de la pertinence du premier resultat
    assert indices[0][0] in (0, 5), (
        "Le premier resultat devrait etre "
        "un concert a Nancy."
    )

    print("\n[OK] Recherche semantique fonctionnelle")
    print("[OK] Test des embeddings termine avec succes")


if __name__ == "__main__":
    main()
