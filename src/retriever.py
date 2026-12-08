
"""
RagLLM - Retriever LangChain pour FAISS.
"""

import json
import os

from pathlib import Path
from typing import Any

import faiss
import numpy as np

from dotenv import load_dotenv
from pydantic import ConfigDict

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-base"
)

DEVICE = os.getenv(
    "EMBEDDING_DEVICE",
    "cpu"
)

TOP_K = int(
    os.getenv("RETRIEVAL_TOP_K", "5")
)

INDEX_DIR = ROOT_DIR / os.getenv(
    "FAISS_INDEX_PATH",
    "vectorstore/faiss"
)


class OpenAgendaRetriever(BaseRetriever):

    index: Any
    chunks: list[dict]
    embeddings: Any
    k: int = 5

    model_config = ConfigDict(
        arbitrary_types_allowed=True
    )

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager
    ) -> list[Document]:

        if not query.strip():
            return []

        if self.k <= 0:
            return []

        # Vectorisation de la question

        query_vector = np.asarray(
            [
                self.embeddings.embed_query(
                    f"query: {query}"
                )
            ],
            dtype=np.float32
        )

        # Recherche de candidats dans FAISS

        candidate_count = min(
            self.k * 8,
            self.index.ntotal
        )

        scores, positions = self.index.search(
            query_vector,
            candidate_count
        )

        documents = []
        seen_events = set()

        for score, position in zip(
            scores[0],
            positions[0]
        ):

            if position < 0:
                continue

            chunk = self.chunks[int(position)]

            event_id = chunk["event_id"]

            # Eviter plusieurs resultats
            # provenant du meme evenement

            if event_id in seen_events:
                continue

            seen_events.add(event_id)

            metadata = {
                **chunk["metadata"],
                "chunk_id": chunk["chunk_id"],
                "chunk_index": chunk["chunk_index"],
                "score": float(score)
            }

            document = Document(
                page_content=chunk["text"],
                metadata=metadata
            )

            documents.append(document)

            if len(documents) >= self.k:
                break

        return documents


def create_retriever(k: int = TOP_K):

    index = faiss.read_index(
        str(INDEX_DIR / "index.faiss")
    )

    with (INDEX_DIR / "metadata.json").open(
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "Correspondance index / metadonnees invalide."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={
            "device": DEVICE
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    return OpenAgendaRetriever(
        index=index,
        chunks=chunks,
        embeddings=embeddings,
        k=k
    )
