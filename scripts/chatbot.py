
"""
RagLLM - Chatbot interactif Puls-Events.

Interface en ligne de commande permettant
d'interroger la chaine RAG.

Chaque question est traitee independamment,
sans historique de conversation.
"""

import time

from src.rag_chain import create_rag_chain


EXIT_COMMANDS = {
    "quit",
    "exit",
    "quitter",
    "q"
}


def main():

    print("=" * 70)
    print("Puls-Events - Assistant intelligent")
    print("=" * 70)

    print(
        "\nRecherche et recommandation d'evenements "
        "dans la region Grand Est."
    )

    print("\nChargement du chatbot...")

    try:

        start_time = time.perf_counter()

        rag_chain = create_rag_chain()

        loading_time = (
            time.perf_counter() - start_time
        )

    except Exception as error:

        print(
            f"\n[ERROR] Impossible de charger "
            f"le chatbot : {error}"
        )

        return

    print(
        f"[OK] Chatbot charge en "
        f"{loading_time:.2f} secondes."
    )

    print("\nTu peux maintenant poser tes questions.")

    print(
        "Saisis 'quitter' pour terminer "
        "la conversation."
    )

    print("-" * 70)

    while True:

        try:

            question = input(
                "\nVous : "
            ).strip()

            if not question:

                print(
                    "Veuillez saisir une question."
                )

                continue

            if question.casefold() in EXIT_COMMANDS:

                print(
                    "\nPuls-Events : Au revoir !"
                )

                break

            start_time = time.perf_counter()

            result = rag_chain.invoke(question)

            elapsed_time = (
                time.perf_counter() - start_time
            )

            print(
                "\nPuls-Events :\n"
            )

            print(result["answer"])

            print(
                f"\n[Temps de reponse : "
                f"{elapsed_time:.2f} s]"
            )

            print("-" * 70)

        except (KeyboardInterrupt, EOFError):

            print(
                "\n\nPuls-Events : Au revoir !"
            )

            break

        except Exception as error:

            print(
                f"\n[ERROR] Une erreur est survenue : "
                f"{error}"
            )

            print(
                "Vous pouvez poser une nouvelle question."
            )


if __name__ == "__main__":
    main()
