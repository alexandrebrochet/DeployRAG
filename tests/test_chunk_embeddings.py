
"""
RagLLM - Tests des embeddings des chunks.
"""

import json

from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "processed"


@pytest.fixture(scope="module")
def chunks():

    with (DATA_DIR / "chunks.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


@pytest.fixture(scope="module")
def embeddings():

    return np.load(
        DATA_DIR / "chunk_embeddings.npy",
        allow_pickle=False
    )


@pytest.fixture(scope="module")
def embedding_ids():

    with (DATA_DIR / "chunk_embedding_ids.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def test_embeddings_not_empty(embeddings):

    assert embeddings.size > 0


def test_embeddings_dimensions(embeddings):

    assert embeddings.ndim == 2

    assert embeddings.shape[1] == 768


def test_embeddings_dtype(embeddings):

    assert embeddings.dtype == np.float32


def test_embeddings_finite(embeddings):

    assert np.isfinite(embeddings).all()


def test_embeddings_normalized(embeddings):

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-5
    )


def test_embeddings_count(embeddings, chunks):

    assert len(embeddings) == len(chunks)


def test_embedding_ids_count(embeddings, embedding_ids):

    assert len(embedding_ids) == len(embeddings)


def test_embedding_ids_unique(embedding_ids):

    assert len(embedding_ids) == len(set(embedding_ids))


def test_embedding_ids_order(chunks, embedding_ids):

    expected_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    assert embedding_ids == expected_ids



