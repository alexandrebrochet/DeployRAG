import os
import json
import asyncio
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall
)


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

DATASET_FILE = ROOT_DIR / "results/ragas_dataset.json"

MISTRAL_MODEL = os.getenv(
    "MISTRAL_MODEL",
    "mistral-small-latest"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base"
)

EMBEDDING_DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)
def create_evaluator():

    api_key = os.getenv("MISTRAL_API_KEY")

    if not api_key:
        raise ValueError("MISTRAL_API_KEY absente.")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.mistral.ai/v1",
        timeout=120.0
    )

    llm = llm_factory(
        model=MISTRAL_MODEL,
        provider="openai",
        client=client,
        temperature=0.0,
        max_tokens=8192
    )

    return llm
def create_embeddings():

    return HuggingFaceEmbeddings(
        model=EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE,
        normalize_embeddings=True
    )


async def main():

    print("=" * 60)
    print("RagLLM - Premier test Ragas")
    print("=" * 60)

    with DATASET_FILE.open(encoding="utf-8") as file:
        dataset = json.load(file)

    sample = dataset[0]

    question = sample["user_input"]
    response = sample["response"]
    reference = sample["reference"]
    contexts = sample["retrieved_contexts"]

    print(f"\nQuestion : {question}")
    print(f"\nReponse : {response}")
    print(f"\nReference : {reference}")
    print(f"\nNombre de contextes : {len(contexts)}")

    print("\nInitialisation de Mistral...")

    llm = create_evaluator()

    print("Initialisation des embeddings...")

    embeddings = create_embeddings()

    metrics = [
        (
            "Faithfulness",
            Faithfulness(llm=llm),
            {
                "user_input": question,
                "response": response,
                "retrieved_contexts": contexts
            }
        ),
        (
            "Answer Relevancy",
            AnswerRelevancy(
                llm=llm,
                embeddings=embeddings
            ),
            {
                "user_input": question,
                "response": response
            }
        ),
        (
            "Context Precision",
            ContextPrecisionWithReference(llm=llm),
            {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": contexts
            }
        ),
        (
            "Context Recall",
            ContextRecall(llm=llm),
            {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": contexts
            }
        )
    ]

    print("\nEvaluation des metriques")
    print("-" * 60)

    total_start = perf_counter()

    errors = 0

    for name, metric, arguments in metrics:

        start = perf_counter()

        try:

            result = await metric.ascore(**arguments)

            elapsed = perf_counter() - start

            print(
                f"[OK] {name:20} : "
                f"{result.value:.4f} "
                f"({elapsed:.2f} s)"
            )

        except Exception as exc:

            errors += 1

            print(
                f"[ERREUR] {name} : "
                f"{type(exc).__name__} - {exc}"
            )

    total_elapsed = perf_counter() - total_start

    print("-" * 60)
    print(f"Temps total : {total_elapsed:.2f} s")
    print(f"Metriques validees : {4 - errors}/4")

    if errors:
        raise SystemExit(1)

    print("\n[SUCCESS] Integration Ragas validee.")


if __name__ == "__main__":
    asyncio.run(main())