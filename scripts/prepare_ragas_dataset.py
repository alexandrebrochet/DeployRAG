import json
from pathlib import Path

from langchain_core.documents import Document
from ragas import EvaluationDataset, SingleTurnSample

from src.rag_chain import format_documents


ROOT_DIR = Path(__file__).resolve().parents[1]

EVALUATION_FILE = ROOT_DIR / "results/rag_evaluation.json"

METADATA_FILE = (
    ROOT_DIR
    / "backups/reference_v0.4.0/faiss/metadata.json"
)

OUTPUT_FILE = (
    ROOT_DIR / "results/ragas_dataset.json"
)


def load_json(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def prepare_dataset():

    evaluation = load_json(EVALUATION_FILE)
    metadata = load_json(METADATA_FILE)

    chunks = {
        chunk["chunk_id"]: chunk
        for chunk in metadata
    }

    samples = []
    question_ids = []

    for result in evaluation["results"]:

        if result.get("error"):
            raise ValueError(
                f"Evaluation initiale en erreur : {result['id']}"
            )

        documents = []

        for source in result["retrieved_sources"]:

            chunk_id = source["chunk_id"]

            if chunk_id not in chunks:
                raise ValueError(
                    f"Chunk introuvable : {chunk_id}"
                )

            chunk = chunks[chunk_id]

            document = Document(
                page_content=chunk["text"],
                metadata=source
            )

            documents.append(document)

        contexts = []

        if documents:
            formatted_context = format_documents(documents)

            contexts = formatted_context.split(
                "\n\n---\n\n"
            )

            if len(contexts) != len(documents):
                raise ValueError(
                    f"Nombre de contextes incorrect : {result['id']}"
                )

        sample = SingleTurnSample(
            user_input=result["question"],
            response=result["answer"],
            reference=result["reference_answer"],
            retrieved_contexts=contexts
        )

        samples.append(sample)
        question_ids.append(result["id"])

    dataset = EvaluationDataset(samples=samples)

    return dataset, question_ids


def save_dataset(dataset, question_ids):

    records = []

    for question_id, sample in zip(
        question_ids,
        dataset.samples,
        strict=True
    ):

        records.append({
            "id": question_id,
            **sample.model_dump()
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2
        )


def main():

    print("=" * 60)
    print("RagLLM - Preparation du dataset Ragas")
    print("=" * 60)

    dataset, question_ids = prepare_dataset()

    save_dataset(dataset, question_ids)

    total_contexts = sum(
        len(sample.retrieved_contexts or [])
        for sample in dataset.samples
    )

    empty_contexts = sum(
        not sample.retrieved_contexts
        for sample in dataset.samples
    )

    print(f"Questions : {len(dataset.samples)}")
    print(f"Contextes : {total_contexts}")
    print(f"Questions sans contexte : {empty_contexts}")

    print("\nQuestions sans contexte :")

    for question_id, sample in zip(
        question_ids,
        dataset.samples,
        strict=True
    ):

        if not sample.retrieved_contexts:
            print(f"- {question_id} : {sample.user_input}")

    print("\nPremier exemple :")

    first = dataset.samples[0]

    print("Question :", first.user_input)
    print("\nReference :", first.reference)
    print("\nReponse :", first.response)

    if first.retrieved_contexts:
        print("\nPremier contexte :")
        print(first.retrieved_contexts[0])

    print(f"\nFichier genere : {OUTPUT_FILE}")

    print("\n[OK] Dataset Ragas prepare.")


if __name__ == "__main__":
    main()