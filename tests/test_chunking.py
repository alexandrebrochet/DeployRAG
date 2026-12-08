
"""
RagLLM - Tests du chunking Open Agenda.
"""

import json

from pathlib import Path
from collections import Counter

import pytest


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "processed"


@pytest.fixture(scope="module")
def events():

    with (DATA_DIR / "events.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


@pytest.fixture(scope="module")
def chunks():

    with (DATA_DIR / "chunks.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def test_chunks_not_empty(chunks):

    assert len(chunks) > 0


def test_chunk_count(chunks, events):

    assert len(chunks) >= len(events)


def test_unique_chunk_ids(chunks):

    ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    assert len(ids) == len(set(ids))


def test_all_events_represented(chunks, events):

    event_ids = {
        event["id"]
        for event in events
    }

    chunk_event_ids = {
        chunk["event_id"]
        for chunk in chunks
    }

    assert event_ids == chunk_event_ids


def test_no_empty_chunks(chunks):

    assert all(
        chunk["text"].strip()
        for chunk in chunks
    )


def test_token_limit(chunks):

    assert all(
        0 < chunk["token_count"] <= 512
        for chunk in chunks
    )


def test_chunk_identifiers(chunks):

    for chunk in chunks:

        expected_id = (
            f"{chunk['event_id']}_"
            f"{chunk['chunk_index']}"
        )

        assert chunk["chunk_id"] == expected_id


def test_chunk_indexes(chunks):

    for chunk in chunks:

        assert (
            0 <= chunk["chunk_index"]
            < chunk["total_chunks"]
        )


def test_total_chunks_consistency(chunks):

    counts = Counter(
        chunk["event_id"]
        for chunk in chunks
    )

    for chunk in chunks:

        assert (
            chunk["total_chunks"]
            == counts[chunk["event_id"]]
        )


def test_required_metadata(chunks):

    required_fields = {
        "event_id",
        "title",
        "description",
        "city",
        "department",
        "region",
        "location_name",
        "address",
        "postal_code",
        "start_date",
        "end_date",
        "conditions",
        "status",
        "url"
    }

    for chunk in chunks:

        assert required_fields.issubset(
            chunk["metadata"]
        )


def test_metadata_event_id(chunks):

    for chunk in chunks:

        assert (
            chunk["metadata"]["event_id"]
            == chunk["event_id"]
        )


def test_metadata_region(chunks):

    assert all(
        chunk["metadata"]["region"] == "Grand Est"
        for chunk in chunks
    )

