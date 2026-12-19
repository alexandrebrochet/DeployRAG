
"""
RagLLM - Retriever LangChain pour Open Agenda.

Recherche hybride associant :
- similarite semantique FAISS ;
- filtrage geographique et temporel ;
- reclassement lexical ;
- deduplication des evenements.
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

from src.filters import (
    extract_filters,
    matches_filters
)

from src.lexical import (
    extract_keywords,
    lexical_score,
    hybrid_score,
    LEXICAL_WEIGHT
)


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
    """
    Retriever hybride utilisant FAISS et les
    metadonnees des evenements Open Agenda.
    """

    index: Any

    chunks: list[dict]

    embeddings: Any

    cities: list[str]

    departments: list[str]

    event_texts: dict[str, str]

    k: int = 5

    lexical_weight: float = LEXICAL_WEIGHT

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

        if self.index.ntotal == 0:
            return []

        # 1. Extraction des filtres

        filters = extract_filters(
            query,
            self.cities,
            self.departments
        )

        # 2. Extraction des mots-cles

        keywords = extract_keywords(
            query,
            filters
        )

        # 3. Vectorisation de la question

        query_vector = np.asarray(
            [
                self.embeddings.embed_query(
                    f"query: {query}"
                )
            ],
            dtype=np.float32
        )

        # 4. Recherche semantique FAISS

        scores, positions = self.index.search(
            query_vector,
            self.index.ntotal
        )

        candidates = []

        seen_events = set()

        # 5. Filtrage des evenements

        for score, position in zip(
            scores[0],
            positions[0]
        ):

            if position < 0:
                continue

            chunk = self.chunks[int(position)]

            event_id = chunk["event_id"]

            if event_id in seen_events:
                continue

            metadata = chunk["metadata"]

            if not matches_filters(
                metadata,
                filters
            ):
                continue

            seen_events.add(event_id)

            # 6. Calcul du score lexical

            keyword_score = lexical_score(
                self.event_texts[event_id],
                keywords
            )

            semantic_score = float(score)

            # 7. Calcul du score hybride

            ranking_score = hybrid_score(
                semantic_score,
                keyword_score,
                self.lexical_weight
            )

            candidates.append({
                "chunk": chunk,
                "semantic_score": semantic_score,
                "lexical_score": keyword_score,
                "hybrid_score": ranking_score
            })

        # 8. Reclassement des evenements

        candidates.sort(
            key=lambda item: item["hybrid_score"],
            reverse=True
        )

        # 9. Construction des documents LangChain

        documents = []

        for candidate in candidates[:self.k]:

            chunk = candidate["chunk"]

            document_metadata = {
                **chunk["metadata"],
                "chunk_id": chunk["chunk_id"],
                "chunk_index": chunk["chunk_index"],
                "score": candidate["semantic_score"],
                "lexical_score": candidate["lexical_score"],
                "hybrid_score": candidate["hybrid_score"]
            }

            document = Document(
                page_content=chunk["text"],
                metadata=document_metadata
            )

            documents.append(document)

        return documents


def create_retriever(
    k: int = TOP_K,
    index_dir: Path | None = None
) -> OpenAgendaRetriever:
    """
    Charge l'index FAISS, les metadonnees
    et le modele d'embeddings.
    """

    index_dir = (
        Path(index_dir)
        if index_dir is not None
        else INDEX_DIR
    )

    index = faiss.read_index(
        str(index_dir / "index.faiss")
    )

    with (index_dir / "metadata.json").open(
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if index.ntotal != len(chunks):

        raise ValueError(
            "Correspondance index / metadonnees invalide."
        )

    # Extraction des villes

    cities = sorted({
        chunk["metadata"]["city"]
        for chunk in chunks
        if chunk["metadata"].get("city")
    })

    # Extraction des departements

    departments = sorted({
        chunk["metadata"]["department"]
        for chunk in chunks
        if chunk["metadata"].get("department")
    })

    # Regroupement des textes par evenement

    grouped_texts = {}

    for chunk in chunks:

        event_id = chunk["event_id"]

        grouped_texts.setdefault(
            event_id,
            []
        ).append(chunk["text"])

    event_texts = {
        event_id: "\n".join(parts)
        for event_id, parts in grouped_texts.items()
    }

    # Chargement du modele d'embeddings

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
        cities=cities,
        departments=departments,
        event_texts=event_texts,
        k=k
    )
