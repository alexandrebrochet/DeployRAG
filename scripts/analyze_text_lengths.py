
"""
RagLLM - Analyse de la longueur des textes.

Mesure du nombre de tokens par evenement
avant decoupage en chunks.
"""

import json
import os

from pathlib import Path

import numpy as np

from dotenv import load_dotenv
from transformers import AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base"
)

INPUT_FILE = (
    ROOT_DIR / "data" / "processed" / "events.json"
)

CHUNK_SIZE = 400
MODEL_MAX_TOKENS = 512


def main():

    print("=" * 60)
    print("RagLLM - Analyse de la longueur des textes")
    print("=" * 60)

    with INPUT_FILE.open(
        "r", encoding="utf-8"
    ) as file:
        events = json.load(file)

    if not events:
        raise ValueError("Aucun evenement disponible.")

    print(f"\nEvenements : {len(events)}")
    print(f"Modele : {MODEL_NAME}")

    print("\nChargement du tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    print("\nAnalyse des textes...")

    lengths = []

    for event in events:

        tokens = tokenizer.encode(
            event["text"],
            add_special_tokens=False,
            truncation=False,
            verbose=False
        )

        lengths.append(len(tokens))

    lengths = np.asarray(lengths)

    overhead = len(
        tokenizer.encode(
            "passage: ",
            add_special_tokens=True
        )
    )

    print("\n--- Statistiques ---")

    print(f"Minimum : {lengths.min()} tokens")
    print(f"Maximum : {lengths.max()} tokens")
    print(f"Moyenne : {lengths.mean():.2f} tokens")
    print(f"Mediane : {np.median(lengths):.2f} tokens")

    for percentile in [75, 90, 95, 99]:

        value = np.percentile(
            lengths,
            percentile
        )

        print(f"Percentile {percentile} : {value:.2f} tokens")

    print("\n--- Distribution ---")

    ranges = [
        (0, 100),
        (101, 200),
        (201, 300),
        (301, 400),
        (401, 512),
        (513, 1000),
        (1001, float("inf"))
    ]

    for lower, upper in ranges:

        count = np.sum(
            (lengths >= lower)
            & (lengths <= upper)
        )

        percentage = count / len(lengths) * 100

        print(
            f"{lower:>4} - {str(upper):>4} tokens : "
            f"{count:>6} ({percentage:.2f} %)"
        )

    above_chunk_size = np.sum(
        lengths > CHUNK_SIZE
    )

    above_model_limit = np.sum(
        lengths + overhead > MODEL_MAX_TOKENS
    )

    print("\n--- Impact du chunking ---")

    print(
        f"Textes de plus de {CHUNK_SIZE} tokens : "
        f"{above_chunk_size}"
    )

    print(
        f"Textes depassant la limite estimee du modele : "
        f"{above_model_limit}"
    )

    print(
        f"Pourcentage potentiellement tronque : "
        f"{above_model_limit / len(lengths) * 100:.2f} %"
    )

    print("\n--- Les 10 textes les plus longs ---")

    indices = np.argsort(lengths)[-10:][::-1]

    for index in indices:

        event = events[index]

        print(
            f"{lengths[index]:>5} tokens | "
            f"{event['id']} | "
            f"{event['title'][:80]}"
        )

    print("\n" + "=" * 60)
    print("[SUCCESS] Analyse terminee")
    print("=" * 60)


if __name__ == "__main__":
    main()
