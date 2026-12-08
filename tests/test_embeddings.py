
import json
from pathlib import Path

import numpy as np
import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"


@pytest.fixture(scope="module")
def embeddings():
    return np.load(
        DATA_DIR / "embeddings.npy",
        allow_pickle=False
    )


@pytest.fixture(scope="module")
def embedding_ids():
    with (DATA_DIR / "embedding_ids.json").open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


@pytest.fixture(scope="module")
def events():
    with (DATA_DIR / "events.json").open(
        encoding="utf-8"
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
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_embeddings_count(embeddings, events):
    assert embeddings.shape[0] == len(events)


def test_embedding_ids_count(embeddings, embedding_ids):
    assert len(embedding_ids) == embeddings.shape[0]


def test_embedding_ids_unique(embedding_ids):
    assert len(embedding_ids) == len(set(embedding_ids))


def test_embedding_ids_alignment(embedding_ids, events):
    expected_ids = [event["id"] for event in events]
    assert embedding_ids == expected_ids
