
"""
RagLLM - Experimentation de recherche hybride.

Comparaison du classement semantique FAISS
avec un reclassement lexical simple.
"""

import re

from datetime import datetime
from zoneinfo import ZoneInfo

from src.retriever import create_retriever

from src.filters import (
    extract_filters,
    normalize_text
)

from scripts.compare_retrieval import search


SCENARIOS = [
    (
        "Quels concerts sont prevus prochainement a Nancy ?",
        ["concert", "concerts"]
    ),
    (
        "Quels concerts ont eu lieu a Nancy ?",
        ["concert", "concerts"]
    ),
    (
        "Des expositions en octobre 2026 a Strasbourg",
        ["exposition", "expositions"]
    ),
    (
        "Des randonnees dans les Vosges",
        ["randonnee", "randonnees", "rando"]
    )
]

WEIGHTS = [0.0, 0.05, 0.10, 0.15]

TARGET_EVENT_ID = "15192260"


def lexical_score(text, keywords):

    normalized = normalize_text(text)

    for keyword in keywords:

        pattern = (
            r"\b"
            + re.escape(normalize_text(keyword))
            + r"\b"
        )

        if re.search(pattern, normalized):
            return 1.0

    return 0.0


def main():

    print("=" * 70)
    print("RagLLM - Recherche hybride")
    print("=" * 70)

    retriever = create_retriever()

    now = datetime(
        2026, 12, 8, 13, 35,
        tzinfo=ZoneInfo("Europe/Paris")
    )

    # Regroupement des textes par evenement.

    event_texts = {}

    for chunk in retriever.chunks:

        event_id = chunk["event_id"]

        event_texts.setdefault(
            event_id, []
        ).append(chunk["text"])

    event_texts = {
        event_id: "\n".join(parts)
        for event_id, parts in event_texts.items()
    }

    for question, keywords in SCENARIOS:

        print("\n" + "=" * 70)
        print("Question :", question)
        print("Mots-cles :", keywords)
        print("=" * 70)

        filters = extract_filters(
            question,
            retriever.cities,
            retriever.departments,
            now
        )

        results = search(
            retriever,
            question,
            filters
        )

        print(
            "Evenements admissibles :",
            len(results)
        )

        for result in results:

            result["lexical_score"] = lexical_score(
                event_texts[result["event_id"]],
                keywords
            )

        for weight in WEIGHTS:

            ranked = sorted(
                results,
                key=lambda result: (
                    result["score"]
                    + weight * result["lexical_score"]
                ),
                reverse=True
            )

            print("\n" + "-" * 50)
            print(f"Ponderation lexicale : {weight:.2f}")
            print("-" * 50)

            for rank, result in enumerate(
                ranked[:5],
                start=1
            ):

                hybrid_score = (
                    result["score"]
                    + weight * result["lexical_score"]
                )

                print(
                    f"{rank}. {result['title']}"
                )

                print(
                    f"   FAISS : {result['score']:.4f}"
                    f" | Lexical : "
                    f"{result['lexical_score']:.1f}"
                    f" | Hybride : {hybrid_score:.4f}"
                )

            if question == SCENARIOS[0][0]:

                target_rank = next(
                    (
                        rank
                        for rank, result in enumerate(
                            ranked,
                            start=1
                        )
                        if result["event_id"]
                        == TARGET_EVENT_ID
                    ),
                    None
                )

                print(
                    "Position de SNIPER :",
                    target_rank
                )

    print("\nAucun appel API Mistral effectue.")

    print("[SUCCESS] Comparaison hybride terminee")


if __name__ == "__main__":
    main()
