
"""
RagLLM - Puls-Events

Test de connexion a Mistral AI via LangChain.
"""

import os
import time

from pathlib import Path
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI


def main():
    root_dir = Path(__file__).resolve().parents[1]
    load_dotenv(root_dir / ".env")

    api_key = os.getenv("MISTRAL_API_KEY")
    model = os.getenv("MISTRAL_MODEL", "mistral-small-latest")

    print("=" * 60)
    print("RagLLM - Test Mistral AI")
    print("=" * 60)

    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY absente du fichier .env"
        )

    print("[OK] Cle API presente")
    print(f"Modele : {model}")

    llm = ChatMistralAI(
        model=model,
        temperature=0.0,
        api_key=api_key,
        timeout=30,
        max_retries=2,
    )

    question = (
        "Explique en deux phrases ce qu'est "
        "un systeme RAG en intelligence artificielle."
    )

    print(f"\nQuestion : {question}")

    start = time.perf_counter()

    response = llm.invoke(question)

    elapsed = time.perf_counter() - start

    print("\nReponse :")
    print(response.content)

    print(f"\nTemps de reponse : {elapsed:.2f} secondes")

    if response.usage_metadata:
        print("\nUtilisation des tokens :")
        print(response.usage_metadata)

    print("\n[OK] Connexion Mistral AI fonctionnelle")


if __name__ == "__main__":
    main()
