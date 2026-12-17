
"""
RagLLM - Comparaison des formulations de recherche.

Evaluation de la pertinence semantique avec
des filtres geographiques et temporels identiques.

Aucun appel a l'API Mistral.
"""

import time

import numpy as np

from datetime import datetime
from zoneinfo import ZoneInfo

from src.retriever import create_retriever

from src.filters import (
    extract_filters,
    matches_filters
)


QUESTION = (
    "Quels concerts sont prevus prochainement a Nancy ?"
)

TARGET_EVENT_ID = "15192260"

QUERIES = {
    "A - Question complete":
        QUESTION,

    "B - Question simplifiee":
        "Quels concerts sont prevus ?",

    "C - Thematique seule":
        "Concerts",

    "D - Thematique enrichie":
        "Concerts, musique, spectacles musicaux",

    "E - Formulation naturelle":
        "Je recherche un concert ou un evenement musical"
}


def search(retriever, query, filters):
    """
    Classe tous les evenements admissibles
    pour une formulation donnee.
    """

    query_vector = np.asarray(
        [
            retriever.embeddings.embed_query(
                f"query: {query}"
            )
        ],
        dtype=np.float32
    )

    scores, positions = retriever.index.search(
        query_vector,
        retriever.index.ntotal
    )

    results = []

    seen_events = set()

    for score, position in zip(
        scores[0],
        positions[0]
    ):

        if position < 0:
            continue

        chunk = retriever.chunks[int(position)]

        event_id = chunk["event_id"]

        if event_id in seen_events:
            continue

        metadata = chunk["metadata"]

        if not matches_filters(metadata, filters):
            continue

        seen_events.add(event_id)

        results.append({
            "event_id": event_id,
            "title": metadata["title"],
            "city": metadata["city"],
            "description": metadata.get(
                "description", ""
            ),
            "score": float(score)
        })

    return results


def main():

    print("=" * 70)
    print("RagLLM - Comparaison des recherches semantiques")
    print("=" * 70)

    retriever = create_retriever()

    # Date fixe pour rendre le test reproductible.

    now = datetime(
        2026, 12, 8, 13, 35,
        tzinfo=ZoneInfo("Europe/Paris")
    )

    filters = extract_filters(
        QUESTION,
        retriever.cities,
        retriever.departments,
        now
    )

    print("Question initiale :", QUESTION)
    print("Villes :", filters.cities)
    print("Mode :", filters.temporal_mode)
    print("Date de reference :", now)

    summary = []

    for label, query in QUERIES.items():

        print("\n" + "=" * 70)
        print(label)
        print("Recherche :", query)
        print("=" * 70)

        start = time.perf_counter()

        results = search(
            retriever,
            query,
            filters
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        print(
            "Evenements admissibles :",
            len(results)
        )

        print(f"Temps : {elapsed:.2f} ms")

        print("\nTOP 5 :")

        for rank, result in enumerate(
            results[:5],
            start=1
        ):

            print(
                f"{rank}. "
                f"[{result['score']:.4f}] "
                f"{result['title']}"
            )

        target_rank = None
        target_score = None

        for rank, result in enumerate(
            results,
            start=1
        ):

            if result["event_id"] == TARGET_EVENT_ID:

                target_rank = rank
                target_score = result["score"]

                break

        print("\nPosition de SNIPER :", target_rank)

        if target_score is not None:

            print(
                f"Score de SNIPER : "
                f"{target_score:.4f}"
            )

        summary.append({
            "method": label,
            "rank": target_rank,
            "score": target_score
        })

    print("\n" + "=" * 70)
    print("SYNTHESE COMPARATIVE")
    print("=" * 70)

    for item in summary:

        score = (
            f"{item['score']:.4f}"
            if item["score"] is not None
            else "N/A"
        )

        print(
            f"{item['method']} | "
            f"Position : {item['rank']} | "
            f"Score : {score}"
        )

    print("\nAucun appel API Mistral effectue.")

    print("[SUCCESS] Comparaison terminee")


if __name__ == "__main__":
    main()
