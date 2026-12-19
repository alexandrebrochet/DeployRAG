import csv
import json

from pathlib import Path
from datetime import datetime

from scripts.evaluate_ragas import (
    build_summary,
    METRIC_NAMES
)


ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "results"

INPUT_FILE = RESULTS_DIR / "ragas_evaluation.json"

OUTPUT_JSON = RESULTS_DIR / "ragas_evaluation_final.json"
OUTPUT_CSV = RESULTS_DIR / "ragas_evaluation_final.csv"


CORRECTIONS = {
    "Q028": {
        "metric": "faithfulness",
        "score": 0.5000,
        "duration": 3.07,
        "initial_error": "ValueError",
        "source": "ragas_diagnostic.txt"
    },
    "Q030": {
        "metric": "faithfulness",
        "score": 0.8462,
        "duration": 10.85,
        "initial_error": "IncompleteOutputException",
        "source": "ragas_diagnostic_q030.txt"
    }
}


def main():

    with INPUT_FILE.open(encoding="utf-8") as file:
        evaluation = json.load(file)

    results = evaluation["results"]

    original_summary = evaluation["summary"]

    print("=" * 60)
    print("RagLLM - Consolidation des resultats Ragas")
    print("=" * 60)

    corrected = []

    for row in results:

        question_id = row["id"]

        if question_id not in CORRECTIONS:
            continue

        correction = CORRECTIONS[question_id]

        metric = correction["metric"]

        if row["errors"].get(metric) != correction["initial_error"]:
            raise ValueError(
                f"Erreur initiale inattendue : {question_id}"
            )

        row[metric] = correction["score"]

        row["errors"].pop(metric)

        corrected.append({
            "id": question_id,
            **correction
        })

        print(
            f"[OK] {question_id} - "
            f"{metric} : {correction['score']:.4f}"
        )

    if len(corrected) != len(CORRECTIONS):
        raise ValueError("Corrections incompletes")

    summary = build_summary(
        results,
        original_summary["total_questions"],
        original_summary["started_at"]
    )

    summary["consolidated_at"] = (
        datetime.now().astimezone().isoformat()
    )

    summary["initial_metric_errors"] = (
        original_summary["total_metric_errors"]
    )

    summary["corrected_metrics"] = len(corrected)

    summary["additional_successful_retry_seconds"] = sum(
        item["duration"]
        for item in corrected
    )

    summary["corrections"] = corrected

    payload = {
        "summary": summary,
        "results": results
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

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

    with OUTPUT_CSV.open(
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

    print("\n" + "=" * 60)
    print("RESULTATS FINAUX")
    print("=" * 60)

    valid_scores = 0

    for name, statistics in summary["metrics"].items():

        valid_scores += statistics["valid_scores"]

        print(
            f"{name:20} : "
            f"{statistics['mean']:.4f} "
            f"({statistics['valid_scores']} scores)"
        )

    print(f"\nScores valides : {valid_scores}")

    print(
        "Erreurs restantes : "
        f"{summary['total_metric_errors']}"
    )

    print(f"Corrections : {len(corrected)}")

    print(f"\nJSON : {OUTPUT_JSON}")
    print(f"CSV  : {OUTPUT_CSV}")

    print("\n[SUCCESS] Consolidation terminee.")


if __name__ == "__main__":
    main()