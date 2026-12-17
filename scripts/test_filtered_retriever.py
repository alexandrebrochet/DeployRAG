
"""
RagLLM - Test du retriever FAISS avec filtres.

Aucun appel a l'API Mistral.
"""

import time

from src.retriever import create_retriever


QUESTIONS = [
    "Quels concerts sont prevus prochainement a Nancy ?",
    "Que faire le 18 mars 2027 a Nancy ?",
    "Des sorties ce week-end a Nancy",
    "Quels concerts ont eu lieu a Nancy ?",
    "Des expositions en octobre 2026 a Strasbourg",
    "Des randonnees dans les Vosges",
    "Des evenements a venir dans le Grand Est",
    "Je cherche un concert de jazz a Metz",
    "Des spectacles de theatre a Reims",
    "Des activites pour les enfants a Strasbourg"
]


def main():

    print("=" * 70)
    print("RagLLM - Test du retriever avec filtres")
    print("=" * 70)

    start = time.perf_counter()

    retriever = create_retriever(k=5)

    loading_time = time.perf_counter() - start

    print(f"Vecteurs indexes : {retriever.index.ntotal}")
    print(f"Villes disponibles : {len(retriever.cities)}")
    print(f"Departements disponibles : {len(retriever.departments)}")
    print(f"Temps de chargement : {loading_time:.2f} s")

    search_times = []

    for question in QUESTIONS:

        print("\n" + "=" * 70)
        print("Question :", question)
        print("=" * 70)

        start = time.perf_counter()

        documents = retriever.invoke(question)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        search_times.append(elapsed)

        print(f"Resultats : {len(documents)}")
        print(f"Temps de recherche : {elapsed:.2f} ms")

        for rank, document in enumerate(
            documents,
            start=1
        ):

            metadata = document.metadata

            print("\n" + "-" * 50)

            print(f"Resultat {rank}")
            print(
                f"Score semantique : "
                f"{metadata['score']:.4f}"
            )

            print(
                f"Score lexical : "
                f"{metadata['lexical_score']:.4f}"
            )

            print(
                f"Score hybride : "
                f"{metadata['hybrid_score']:.4f}"
            )
            print("ID :", metadata["event_id"])
            print("Titre :", metadata["title"])
            print("Ville :", metadata["city"])
            print("Departement :", metadata["department"])
            print("Debut :", metadata["start_date"])
            print("Fin :", metadata["end_date"])
            print("Statut :", metadata["status"])

            print(
                "Description :",
                metadata.get("description", "")[:250]
            )

            print("Source :", metadata.get("url", ""))

        if not documents:

            print("Aucun evenement admissible.")

    print("\n" + "=" * 70)
    print("SYNTHESE")
    print("=" * 70)

    print(f"Questions testees : {len(QUESTIONS)}")

    print(
        f"Temps moyen : "
        f"{sum(search_times) / len(search_times):.2f} ms"
    )

    print("Aucun appel API Mistral effectue.")

    print("\n[SUCCESS] Tests du retriever termines")


if __name__ == "__main__":
    main()
