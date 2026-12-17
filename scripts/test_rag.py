
"""
RagLLM - Premier test de la chaine RAG.

Validation de l'integration entre FAISS,
LangChain et Mistral AI.
"""

import time

from src.rag_chain import create_rag_chain


def main():

    print("=" * 70)
    print("RagLLM - Test de la chaine RAG")
    print("=" * 70)

    print("\nChargement de la chaine RAG...")

    start = time.perf_counter()

    rag_chain = create_rag_chain()

    loading_time = time.perf_counter() - start

    print(f"Temps de chargement : {loading_time:.2f} secondes")

    question = (
        "Quels concerts sont prevus prochainement a Nancy ?"
    )

    print("\n" + "=" * 70)
    print("QUESTION")
    print("=" * 70)

    print(question)

    start = time.perf_counter()

    result = rag_chain.invoke(question)

    response_time = time.perf_counter() - start

    print("\n" + "=" * 70)
    print("DOCUMENTS RECUPERES DANS FAISS")
    print("=" * 70)

    for index, document in enumerate(
        result["documents"], start=1
    ):

        metadata = document.metadata

        print(f"\nDocument {index}")
        print("-" * 50)

        print(f"ID : {metadata.get('event_id')}")
        print(f"Titre : {metadata.get('title')}")
        print(f"Ville : {metadata.get('city')}")
        print(f"Lieu : {metadata.get('location_name')}")
        print(f"Debut : {metadata.get('start_date')}")
        print(f"Fin : {metadata.get('end_date')}")
        print(f"Statut : {metadata.get('status')}")
        print(f"Conditions : {metadata.get('conditions')}")
        print(f"Similarite : {metadata.get('score', 0):.4f}")
        print(f"Source : {metadata.get('url')}")

    print("\n" + "=" * 70)
    print("REPONSE GENEREE PAR MISTRAL")
    print("=" * 70)

    print(result["answer"])

    print("\n" + "=" * 70)
    print("PERFORMANCES")
    print("=" * 70)

    print(f"Date de recherche : {result['current_date']}")
    print(f"Documents recuperes : {len(result['documents'])}")
    print(f"Temps de chargement : {loading_time:.2f} secondes")
    print(f"Temps de reponse RAG : {response_time:.2f} secondes")

    if not result["answer"].strip():

        raise ValueError("La reponse generee est vide.")

    print("\n[SUCCESS] Chaine RAG operationnelle")
    print("=" * 70)


if __name__ == "__main__":

    main()
