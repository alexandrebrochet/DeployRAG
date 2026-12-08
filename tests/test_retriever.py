
"""
RagLLM - Tests unitaires du retriever LangChain.
"""

from unittest.mock import Mock

import faiss
import numpy as np
import pytest

from langchain_core.documents import Document

from src.retriever import OpenAgendaRetriever


@pytest.fixture
def retriever():

    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.96, 0.28, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ],
        dtype=np.float32
    )

    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(3)

    index.add(vectors)

    chunks = []

    test_events = [
        ("1", 0, "Concert de jazz", "Nancy"),
        ("1", 1, "Programme du concert", "Nancy"),
        ("2", 0, "Concert classique", "Nancy"),
        ("3", 0, "Exposition de peinture", "Metz"),
        ("4", 0, "Atelier de cuisine", "Reims")
    ]

    for event_id, chunk_index, title, city in test_events:

        chunks.append({
            "chunk_id": f"{event_id}_{chunk_index}",
            "event_id": event_id,
            "chunk_index": chunk_index,
            "text": f"{title} a {city}",
            "metadata": {
                "event_id": event_id,
                "title": title,
                "city": city,
                "region": "Grand Est"
            }
        })

    embeddings = Mock()

    embeddings.embed_query.return_value = [
        1.0, 0.0, 0.0
    ]

    return OpenAgendaRetriever(
        index=index,
        chunks=chunks,
        embeddings=embeddings,
        k=3
    )


def test_retriever_returns_documents(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert isinstance(results, list)

    assert all(
        isinstance(document, Document)
        for document in results
    )


def test_retriever_top_k(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert len(results) == 3


def test_retriever_best_result(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert results[0].metadata["title"] == "Concert de jazz"

    assert results[0].metadata["event_id"] == "1"


def test_retriever_unique_events(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    event_ids = [
        document.metadata["event_id"]
        for document in results
    ]

    assert len(event_ids) == len(set(event_ids))


def test_retriever_best_chunk(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert results[0].metadata["chunk_id"] == "1_0"

    assert results[0].metadata["chunk_index"] == 0


def test_retriever_scores_order(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    scores = [
        document.metadata["score"]
        for document in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_retriever_score_range(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert all(
        -1.00001 <= document.metadata["score"] <= 1.00001
        for document in results
    )


def test_retriever_metadata(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    required_fields = {
        "event_id",
        "title",
        "city",
        "region",
        "chunk_id",
        "chunk_index",
        "score"
    }

    for document in results:

        assert required_fields.issubset(
            document.metadata
        )


def test_retriever_page_content(retriever):

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert results[0].page_content == "Concert de jazz a Nancy"


def test_retriever_query_prefix(retriever):

    retriever.invoke(
        "Concert a Nancy"
    )

    retriever.embeddings.embed_query.assert_called_once_with(
        "query: Concert a Nancy"
    )


@pytest.mark.parametrize(
    "query",
    ["", " ", "   "]
)
def test_retriever_empty_query(retriever, query):

    results = retriever.invoke(query)

    assert results == []

    retriever.embeddings.embed_query.assert_not_called()


def test_retriever_zero_k(retriever):

    retriever.k = 0

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert results == []

    retriever.embeddings.embed_query.assert_not_called()


def test_retriever_k_above_event_count(retriever):

    retriever.k = 10

    results = retriever.invoke(
        "Concert a Nancy"
    )

    assert len(results) == 4
