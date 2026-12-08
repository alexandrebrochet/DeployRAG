
"""
RagLLM - Test de recherche semantique.

Execution :
    python -m scripts.test_retriever
"""

import time

from src.retriever import create_retriever


def main():

    print("=" * 60)
    print("RagLLM - Recherche semantique FAISS")
    print("=" * 60)

    print("\nChargement du retriever...")

    start = time.perf_counter()

    retriever = create_retriever(k=5)

    print(
        f"Temps de chargement : "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    queries = [
        "Je cherche un concert a Nancy",
        "Quelles expositions visiter a Strasbourg ?",
        "Activites pour les enfants a Metz",
        "Randonnees et activites nature dans les Vosges",
        "Spectacles de theatre a Reims"
    ]

    for query in queries:

        print("\n" + "=" * 60)
        print(f"Question : {query}")
        print("=" * 60)

        start = time.perf_counter()

        documents = retriever.invoke(query)

        duration = time.perf_counter() - start

        for position, document in enumerate(
            documents,
            start=1
        ):

            metadata = document.metadata

            print(f"\nResultat {position}")
            print(
                f"Score : {metadata['score']:.4f}"
            )
            print(
                f"Titre : {metadata['title']}"
            )
            print(
                f"Ville : {metadata['city']}"
            )
            print(
                f"Departement : {metadata['department']}"
            )
            print(
                f"Debut : {metadata['start_date']}"
            )
            print(
                f"Fin : {metadata['end_date']}"
            )
            print(
                f"Description : "
                f"{metadata['description'][:250]}"
            )
            print(
                f"URL : {metadata['url']}"
            )

        print(
            f"\nNombre de resultats : {len(documents)}"
        )

        print(
            f"Temps de recherche : "
            f"{duration * 1000:.2f} ms"
        )

    print("\n" + "=" * 60)
    print("[SUCCESS] Tests de recherche executes")
    print("=" * 60)


if __name__ == "__main__":
    main()
