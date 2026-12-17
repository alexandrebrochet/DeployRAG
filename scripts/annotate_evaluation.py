import csv
import json
from collections import Counter
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT_DIR / "results/rag_evaluation.json"
OUTPUT_JSON = ROOT_DIR / "results/rag_evaluation_annotated.json"
OUTPUT_CSV = ROOT_DIR / "results/rag_evaluation_annotated.csv"

# Preannotations a valider manuellement.
EXCEPTIONS = {
    "Q009": (
        "incorrect",
        "La commune attendue, Tournavaux, "
        "n'est pas identifiee. Le filtre geographique "
        "strict est une cause probable."
    ),
    "Q013": (
        "incorrect",
        "La conference attendue a Bar-le-Duc "
        "n'a pas ete retrouvee."
    ),
    "Q029": (
        "partially_correct",
        "L'evenement n'est pas recommande, mais "
        "la reponse ne precise pas que la date est "
        "passee ni que l'evenement est annule."
    )
}


def main():
    with INPUT_FILE.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    results = data["results"]

    for result in results:
        question_id = result["id"]

        rating, comment = EXCEPTIONS.get(
            question_id,
            (
                "correct",
                "Reponse conforme aux informations "
                "principales attendues."
            )
        )

        result["human_rating"] = rating
        result["human_comment"] = comment

    counts = Counter(
        result["human_rating"] for result in results
    )

    total = len(results)

    qualitative_summary = {
        "annotation_status": "pending_human_validation",
        "total": total,
        "correct": counts["correct"],
        "partially_correct": counts["partially_correct"],
        "incorrect": counts["incorrect"],
        "accuracy": counts["correct"] / total,
        "partial_rate": counts["partially_correct"] / total,
        "error_rate": counts["incorrect"] / total
    }

    data["summary"]["qualitative_evaluation"] = (
        qualitative_summary
    )

    with OUTPUT_JSON.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )

    columns = [
        "id",
        "category",
        "question",
        "reference_answer",
        "answer",
        "expected_facts",
        "semantic_similarity",
        "hit_at_5",
        "response_seconds",
        "human_rating",
        "human_comment"
    ]

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns,
            delimiter=";",
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(results)

    print("=" * 60)
    print("EVALUATION QUALITATIVE DU RAG")
    print("=" * 60)

    print(f"Nombre de questions : {total}")
    print(f"Correctes : {counts['correct']}")
    print(
        f"Partiellement correctes : "
        f"{counts['partially_correct']}"
    )
    print(f"Incorrectes : {counts['incorrect']}")

    print(
        f"Taux de reponses correctes : "
        f"{qualitative_summary['accuracy']:.2%}"
    )

    print(
        f"Taux de reponses partielles : "
        f"{qualitative_summary['partial_rate']:.2%}"
    )

    print(
        f"Taux de reponses incorrectes : "
        f"{qualitative_summary['error_rate']:.2%}"
    )

    print("\nStatut : validation humaine requise")

    print(f"\nJSON : {OUTPUT_JSON}")
    print(f"CSV  : {OUTPUT_CSV}")

    print("\nPreannotation terminee.")


if __name__ == "__main__":
    main()