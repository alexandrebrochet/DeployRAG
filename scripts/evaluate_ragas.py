import asyncio
import csv
import json
import math

from pathlib import Path
from datetime import datetime
from time import perf_counter
from statistics import mean

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall
)

from scripts.test_ragas import (
    create_evaluator,
    create_embeddings
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_FILE = ROOT_DIR / "results/ragas_dataset.json"

RESULTS_JSON = ROOT_DIR / "results/ragas_evaluation.json"
RESULTS_CSV = ROOT_DIR / "results/ragas_evaluation.csv"

METRIC_NAMES = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall"
]


def load_dataset():

    with DATASET_FILE.open(encoding="utf-8") as file:
        return json.load(file)


def create_metrics(llm, embeddings):

    return {
        "faithfulness": Faithfulness(llm=llm),

        "answer_relevancy": AnswerRelevancy(
            llm=llm,
            embeddings=embeddings
        ),

        "context_precision":
            ContextPrecisionWithReference(llm=llm),

        "context_recall": ContextRecall(llm=llm)
    }


async def evaluate_sample(sample, metrics):

    question = sample["user_input"]
    response = sample["response"]
    reference = sample["reference"]
    contexts = sample["retrieved_contexts"] or []

    result = {
        "id": sample["id"],
        "question": question,
        "response": response,
        "reference": reference,
        "context_count": len(contexts),
        "errors": {},
        "skipped": {}
    }

    arguments = {
        "faithfulness": {
            "user_input": question,
            "response": response,
            "retrieved_contexts": contexts
        },

        "answer_relevancy": {
            "user_input": question,
            "response": response
        },

        "context_precision": {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts
        },

        "context_recall": {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts
        }
    }

    start = perf_counter()

    for name in METRIC_NAMES:

        result[name] = None

        # Ne pas attribuer artificiellement un score
        # aux metriques sans contexte disponible.
        if not contexts and name != "answer_relevancy":

            result["skipped"][name] = (
                "Aucun contexte disponible"
            )

            print(f"  [N/A] {name}")

            continue

        metric_start = perf_counter()

        try:

            metric_result = await metrics[name].ascore(
                **arguments[name]
            )

            score = float(metric_result.value)

            if not math.isfinite(score):
                raise ValueError("Score non fini")

            result[name] = score

            elapsed = perf_counter() - metric_start

            print(
                f"  [OK] {name:20} : "
                f"{score:.4f} ({elapsed:.2f} s)"
            )

        except Exception as exc:

            result["errors"][name] = type(exc).__name__

            print(
                f"  [ERREUR] {name} : "
                f"{type(exc).__name__}"
            )

    result["evaluation_seconds"] = round(
        perf_counter() - start,
        3
    )

    return result


def build_summary(results, total_questions, started_at):

    summary = {
        "started_at": started_at,
        "total_questions": total_questions,
        "evaluated_questions": len(results),
        "questions_without_context": sum(
            row["context_count"] == 0
            for row in results
        ),
        "questions_with_errors": sum(
            bool(row["errors"])
            for row in results
        ),
        "total_metric_errors": sum(
            len(row["errors"])
            for row in results
        ),
        "metrics": {}
    }

    for name in METRIC_NAMES:

        scores = [
            row[name]
            for row in results
            if row[name] is not None
        ]

        summary["metrics"][name] = {
            "mean": mean(scores) if scores else None,
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "valid_scores": len(scores),
            "skipped": sum(
                name in row["skipped"]
                for row in results
            ),
            "errors": sum(
                name in row["errors"]
                for row in results
            )
        }

    durations = [
        row["evaluation_seconds"]
        for row in results
    ]

    summary["mean_evaluation_seconds"] = (
        mean(durations) if durations else None
    )

    summary["total_evaluation_seconds"] = sum(durations)

    return summary


def save_results(results, summary):

    payload = {
        "summary": summary,
        "results": results
    }

    # Sauvegarde intermediaire apres chaque question.
    temporary_file = RESULTS_JSON.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    temporary_file.replace(RESULTS_JSON)

    columns = [
        "id",
        "question",
        "response",
        "reference",
        "context_count",
        *METRIC_NAMES,
        "evaluation_seconds",
        "errors",
        "skipped"
    ]

    with RESULTS_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            delimiter=";"
        )

        writer.writeheader()

        for result in results:

            row = result.copy()

            row["errors"] = json.dumps(
                row["errors"],
                ensure_ascii=False
            )

            row["skipped"] = json.dumps(
                row["skipped"],
                ensure_ascii=False
            )

            writer.writerow(row)


def print_summary(summary):

    print("\n" + "=" * 60)
    print("RESULTATS GLOBAUX RAGAS")
    print("=" * 60)

    print(
        "Questions evaluees : "
        f"{summary['evaluated_questions']}/"
        f"{summary['total_questions']}"
    )

    print(
        "Questions avec erreurs : "
        f"{summary['questions_with_errors']}"
    )

    print(
        "Questions sans contexte : "
        f"{summary['questions_without_context']}"
    )

    print()

    for name, statistics in summary["metrics"].items():

        score = statistics["mean"]

        displayed_score = (
            f"{score:.4f}"
            if score is not None
            else "N/A"
        )

        print(
            f"{name:20} : {displayed_score} "
            f"({statistics['valid_scores']} scores valides, "
            f"{statistics['skipped']} ignores, "
            f"{statistics['errors']} erreurs)"
        )

    print(
        "\nTemps total des evaluations : "
        f"{summary['total_evaluation_seconds']:.2f} s"
    )

    print(f"\nJSON : {RESULTS_JSON}")
    print(f"CSV  : {RESULTS_CSV}")


async def main():

    print("=" * 60)
    print("RagLLM - Evaluation automatisee Ragas")
    print("=" * 60)

    started_at = datetime.now().astimezone().isoformat()

    dataset = load_dataset()

    print(f"Questions disponibles : {len(dataset)}")

    print("\nInitialisation de Mistral...")
    llm = create_evaluator()

    print("Initialisation des embeddings...")
    embeddings = create_embeddings()

    metrics = create_metrics(llm, embeddings)

    results = []

    for index, sample in enumerate(dataset, start=1):

        print(
            f"\n[{index}/{len(dataset)}] "
            f"{sample['id']}"
        )

        print(sample["user_input"])

        result = await evaluate_sample(sample, metrics)

        results.append(result)

        summary = build_summary(
            results,
            len(dataset),
            started_at
        )

        save_results(results, summary)

    print_summary(summary)

    if summary["total_metric_errors"]:
        print("\n[ATTENTION] Certaines metriques ont echoue.")
        raise SystemExit(1)

    print("\n[SUCCESS] Evaluation Ragas terminee.")


if __name__ == "__main__":
    asyncio.run(main())