
"""
RagLLM - Tests de l'index vectoriel FAISS.
"""

import json
import os

from pathlib import Path

import faiss
import numpy as np
import pytest

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

DATA_DIR = ROOT_DIR / "data" / "processed"

INDEX_DIR = ROOT_DIR / os.getenv(
    "FAISS_INDEX_PATH",
    "vectorstore/faiss"
)

INDEX_FILE = INDEX_DIR / "index.faiss"
METADATA_FILE = INDEX_DIR / "metadata.json"


@pytest.fixture(scope="module")
def index():

    return faiss.read_index(
        str(INDEX_FILE)
    )


@pytest.fixture(scope="module")
def metadata():

    with METADATA_FILE.open(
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
def chunks():

    with (DATA_DIR / "chunks.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


@pytest.fixture(scope="module")
def events():

    with (DATA_DIR / "events.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def test_index_file_exists():

    assert INDEX_FILE.is_file()

    assert INDEX_FILE.stat().st_size > 0


def test_metadata_file_exists():

    assert METADATA_FILE.is_file()

    assert METADATA_FILE.stat().st_size > 0


def test_index_type(index):

    assert isinstance(
        index,
        faiss.IndexFlatIP
    )


def test_index_not_empty(index):

    assert index.ntotal > 0


def test_index_dimensions(index):

    assert index.d == 768


def test_index_trained(index):

    assert index.is_trained


def test_index_metric(index):

    assert (
        index.metric_type
        == faiss.METRIC_INNER_PRODUCT
    )


def test_index_vector_count(index, embeddings):

    assert index.ntotal == len(embeddings)


def test_metadata_count(index, metadata):

    assert index.ntotal == len(metadata)


def test_metadata_consistency(metadata, chunks):

    assert metadata == chunks


def test_all_events_indexed(metadata, events):

    expected_ids = {
        event["id"]
        for event in events
    }

    indexed_ids = {
        chunk["event_id"]
        for chunk in metadata
    }

    assert indexed_ids == expected_ids


def test_indexed_vectors(index, embeddings):

    reconstructed = index.reconstruct_n(
        0,
        index.ntotal
    )

    assert np.array_equal(
        reconstructed,
        embeddings
    )


def test_self_similarity(index, embeddings):

    query = np.ascontiguousarray(
        embeddings[0:1],
        dtype=np.float32
    )

    scores, positions = index.search(
        query,
        1
    )

    assert positions[0][0] >= 0

    assert np.isclose(
        scores[0][0],
        1.0,
        atol=1e-5
    )


def test_search_top_k(index, embeddings):

    query = np.ascontiguousarray(
        embeddings[0:1],
        dtype=np.float32
    )

    k = min(5, index.ntotal)

    scores, positions = index.search(
        query,
        k
    )

    assert scores.shape == (1, k)

    assert positions.shape == (1, k)

    assert np.all(positions >= 0)

    assert np.all(positions < index.ntotal)

    assert len(set(positions[0])) == k


def test_search_scores_order(index, embeddings):

    query = np.ascontiguousarray(
        embeddings[0:1],
        dtype=np.float32
    )

    k = min(5, index.ntotal)

    scores, positions = index.search(
        query,
        k
    )

    assert np.all(
        scores[0][:-1] >= scores[0][1:]
    )
