import asyncio
import json
import traceback

from pathlib import Path
from time import perf_counter

from ragas.metrics.collections import Faithfulness

from scripts.test_ragas import create_evaluator


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_FILE = ROOT_DIR / "results/ragas_dataset.json"

QUESTION_IDS = {"Q030"}

async def main():

    with DATASET_FILE.open(encoding="utf-8") as file:
        dataset = json.load(file)

    llm = create_evaluator()

    metric = Faithfulness(llm=llm)

    for sample in dataset:

        if sample["id"] not in QUESTION_IDS:
            continue

        print("\n" + "=" * 60)
        print("Question :", sample["id"])
        print(sample["user_input"])
        print("\nReponse :", sample["response"])
        print(
            "\nContextes :",
            len(sample["retrieved_contexts"])
        )

        start = perf_counter()

        try:

            result = await metric.ascore(
                user_input=sample["user_input"],
                response=sample["response"],
                retrieved_contexts=sample["retrieved_contexts"]
            )

            print(f"\nScore : {result.value:.4f}")

        except Exception as exc:

            print("\nType :", type(exc).__name__)
            print("Message :", str(exc))

            traceback.print_exc()

        finally:

            print(
                f"Temps : {perf_counter() - start:.2f} s"
            )


if __name__ == "__main__":
    asyncio.run(main())