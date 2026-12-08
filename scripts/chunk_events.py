
"""
RagLLM - Decoupage des evenements en chunks.

Execution :
    python scripts/chunk_events.py
"""

import json
import os
import time

from pathlib import Path
from collections import Counter

from dotenv import load_dotenv
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base"
)

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
MODEL_MAX_TOKENS = 512

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "events.json"
)

OUTPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "chunks.json"
)


def count_tokens(text, tokenizer):
    """Nombre de tokens sans tokens speciaux."""

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )
    )


def create_splitter(tokenizer):
    """Configuration du decoupage LangChain."""

    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=lambda text: count_tokens(
            text, tokenizer
        ),
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )


def build_metadata(event):
    """Metadonnees associees a chaque chunk."""

    return {
        "event_id": event["id"],
        "title": event["title"],
        "description": event["description"],
        "city": event["city"],
        "department": event["department"],
        "region": event["region"],
        "location_name": event["location_name"],
        "address": event["address"],
        "postal_code": event["postal_code"],
        "start_date": event["start_date"],
        "end_date": event["end_date"],
        "conditions": event["conditions"],
        "status": event["status"],
        "url": event["url"]
    }


def chunk_events(events, tokenizer, splitter):
    """Decoupage des evenements."""

    chunks = []

    for event in events:

        text = event["text"]

        original_length = count_tokens(text, tokenizer)

        if original_length <= CHUNK_SIZE:
            parts = [text]
        else:
            parts = splitter.split_text(text)

        metadata = build_metadata(event)

        for index, part in enumerate(parts):

            if original_length <= CHUNK_SIZE:
                chunk_text = part
            else:
                # Conservation du contexte semantique.
                context = (
                    f"Titre : {event['title']}\n"
                    f"Ville : {event['city']}\n"
                )

                context_tokens = tokenizer.encode(
                    context,
                    add_special_tokens=False,
                    truncation=False,
                    verbose=False
                )

                # Limitation du contexte a 80 tokens.
                context = tokenizer.decode(
                    context_tokens[:80],
                    skip_special_tokens=True
                )

                chunk_text = f"{context}\n{part}"

            token_count = len(
                tokenizer.encode(
                    f"passage: {chunk_text}",
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False
                )
            )

            if token_count > MODEL_MAX_TOKENS:
                raise ValueError(
                    f"Chunk trop long : "
                    f"{event['id']}_{index}"
                )

            chunks.append({
                "chunk_id": f"{event['id']}_{index}",
                "event_id": event["id"],
                "chunk_index": index,
                "total_chunks": len(parts),
                "token_count": token_count,
                "text": chunk_text,
                "metadata": metadata
            })

    return chunks


def validate_chunks(chunks, events):

    event_ids = {
        event["id"] for event in events
    }

    chunk_event_ids = {
        chunk["event_id"] for chunk in chunks
    }

    chunk_ids = [
        chunk["chunk_id"] for chunk in chunks
    ]

    assert chunks, "Aucun chunk genere."

    assert event_ids == chunk_event_ids, (
        "Certains evenements sont absents."
    )

    assert len(chunk_ids) == len(set(chunk_ids)), (
        "Identifiants de chunks dupliques."
    )

    assert all(
        chunk["text"].strip()
        for chunk in chunks
    ), "Presence de chunks vides."

    assert all(
        chunk["token_count"] <= MODEL_MAX_TOKENS
        for chunk in chunks
    ), "Limite du modele depassee."

    print("[OK] Tous les evenements sont representes")
    print("[OK] Identifiants des chunks uniques")
    print("[OK] Aucun chunk vide")
    print("[OK] Limite de 512 tokens respectee")


def main():

    start = time.perf_counter()

    print("=" * 60)
    print("RagLLM - Chunking Open Agenda")
    print("=" * 60)

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        events = json.load(file)

    print(f"\nEvenements : {len(events)}")
    print(f"Taille cible : {CHUNK_SIZE} tokens")
    print(f"Chevauchement : {CHUNK_OVERLAP} tokens")

    print("\nChargement du tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    splitter = create_splitter(tokenizer)

    print("\nDecoupage des evenements...")

    chunks = chunk_events(
        events,
        tokenizer,
        splitter
    )

    reusable_count = sum(
        chunk["reuse_embedding"]
        for chunk in chunks
    )

    new_count = len(chunks) - reusable_count

    distribution = Counter(
        chunk["event_id"]
        for chunk in chunks
    )

    chunk_distribution = Counter(
        distribution.values()
    )

    print("\n--- Resultats ---")

    print(f"Evenements : {len(events)}")
    print(f"Nombre total de chunks : {len(chunks)}")

    print(
        f"Evenements decoupes : "
        f"{sum(n > 1 for n in distribution.values())}"
    )

    print(f"Embeddings reutilisables : {reusable_count}")
    print(f"Nouveaux embeddings : {new_count}")

    print(
        f"Longueur maximale : "
        f"{max(c['token_count'] for c in chunks)} tokens"
    )

    print("\n--- Distribution des chunks ---")

    for number, count in sorted(
        chunk_distribution.items()
    ):
        print(
            f"{number} chunk(s) : "
            f"{count} evenement(s)"
        )

    print("\n--- Validation ---")

    validate_chunks(chunks, events)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n--- Fichier genere ---")
    print(OUTPUT_FILE)

    print(
        f"Taille : "
        f"{OUTPUT_FILE.stat().st_size / 1024**2:.2f} Mio"
    )

    print(
        f"Temps total : "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    print("\n" + "=" * 60)
    print("[SUCCESS] Chunking termine")
    print("=" * 60)


if __name__ == "__main__":
    main()
