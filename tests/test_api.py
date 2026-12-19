"""
RagLLM - Tests de l'API REST FastAPI.

Les appels au RAG et la reconstruction sont simules
afin de ne pas utiliser Mistral ni recalculer les embeddings.
"""

import pytest

from unittest.mock import Mock
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from api import main


@pytest.fixture
def mock_chain():

    chain = Mock()

    chain.invoke.return_value = {
        "answer": "Un concert est prevu a Nancy.",
        "documents": [
            Document(
                page_content="Concert a Nancy",
                metadata={
                    "event_id": "123",
                    "title": "Concert de jazz",
                    "city": "Nancy",
                    "url": "https://openagenda.com/events/concert"
                }
            )
        ]
    }

    return chain


@pytest.fixture
def client(monkeypatch, mock_chain):

    monkeypatch.setattr(
        main,
        "create_rag_chain",
        lambda: mock_chain
    )

    monkeypatch.setattr(
        main,
        "recover_index",
        lambda: None
    )

    with TestClient(main.app) as test_client:
        yield test_client


# ============================================================
# GET /health
# ============================================================

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["rag_ready"] is True
    assert data["rebuilding"] is False
    assert data["rebuild_status"] == "idle"
    assert data["rebuild_duration"] is None


def test_health_rag_unavailable(client):

    main.app.state.rag_chain = None

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["rag_ready"] is False
    assert response.json()["status"] == "unavailable"


# ============================================================
# POST /ask
# ============================================================

def test_ask_success(client, mock_chain):

    question = "Quels concerts a Nancy ?"

    response = client.post(
        "/ask",
        json={"question": question}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == question
    assert data["answer"] == "Un concert est prevu a Nancy."
    assert len(data["sources"]) == 1
    assert data["sources"][0]["event_id"] == "123"
    assert data["sources"][0]["title"] == "Concert de jazz"
    assert data["sources"][0]["city"] == "Nancy"
    assert data["response_time"] >= 0

    mock_chain.invoke.assert_called_once_with(question)


def test_ask_strips_whitespace(client, mock_chain):

    response = client.post(
        "/ask",
        json={"question": "  Concert a Nancy ?  "}
    )

    assert response.status_code == 200

    mock_chain.invoke.assert_called_once_with(
        "Concert a Nancy ?"
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": None},
        {"question": 123},
        {"question": "a" * 2001},
        {"question": "Concert", "unknown": True}
    ]
)
def test_ask_invalid_request(client, mock_chain, payload):

    response = client.post(
        "/ask",
        json=payload
    )

    assert response.status_code == 422

    mock_chain.invoke.assert_not_called()


def test_ask_invalid_json(client, mock_chain):

    response = client.post(
        "/ask",
        content="{invalid json",
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422

    mock_chain.invoke.assert_not_called()


def test_ask_without_sources(client, mock_chain):

    mock_chain.invoke.return_value = {
        "answer": "Aucun evenement pertinent identifie.",
        "documents": []
    }

    response = client.post(
        "/ask",
        json={"question": "Concert introuvable"}
    )

    assert response.status_code == 200
    assert response.json()["sources"] == []


def test_ask_rag_unavailable(client):

    main.app.state.rag_chain = None

    response = client.post(
        "/ask",
        json={"question": "Concert a Nancy"}
    )

    assert response.status_code == 503


def test_ask_internal_error(client, mock_chain):

    mock_chain.invoke.side_effect = RuntimeError(
        "Information technique confidentielle"
    )

    response = client.post(
        "/ask",
        json={"question": "Concert a Nancy"}
    )

    assert response.status_code == 500

    assert (
        "Information technique confidentielle"
        not in response.text
    )


# ============================================================
# POST /rebuild
# ============================================================

def test_rebuild_success(client, monkeypatch, mock_chain):

    new_chain = Mock()

    rebuild_mock = Mock(return_value=new_chain)

    monkeypatch.setattr(
        main,
        "rebuild_vectorstore",
        rebuild_mock
    )

    response = client.post("/rebuild")

    assert response.status_code == 202
    assert response.json()["status"] == "accepted"

    rebuild_mock.assert_called_once()

    assert main.app.state.rag_chain is new_chain
    assert main.app.state.rag_chain is not mock_chain
    assert main.app.state.rebuilding is False
    assert main.app.state.rebuild_status == "success"
    assert main.app.state.rebuild_duration >= 0
    assert not main.REBUILD_LOCK.locked()


def test_rebuild_failure(client, monkeypatch, mock_chain):

    rebuild_mock = Mock(
        side_effect=RuntimeError(
            "Echec de la reconstruction"
        )
    )

    monkeypatch.setattr(
        main,
        "rebuild_vectorstore",
        rebuild_mock
    )

    response = client.post("/rebuild")

    assert response.status_code == 202

    assert main.app.state.rag_chain is mock_chain
    assert main.app.state.rebuilding is False
    assert main.app.state.rebuild_status == "failed"
    assert main.app.state.rebuild_duration >= 0
    assert not main.REBUILD_LOCK.locked()


def test_rebuild_already_running(client, monkeypatch):

    rebuild_mock = Mock()

    monkeypatch.setattr(
        main,
        "rebuild_vectorstore",
        rebuild_mock
    )

    main.REBUILD_LOCK.acquire()

    try:

        response = client.post("/rebuild")

        assert response.status_code == 409

        rebuild_mock.assert_not_called()

    finally:

        main.REBUILD_LOCK.release()


def test_health_during_rebuild(client):

    main.app.state.rebuilding = True
    main.app.state.rebuild_status = "running"

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["rag_ready"] is True
    assert data["rebuilding"] is True
    assert data["rebuild_status"] == "running"


def test_ask_during_rebuild(client, mock_chain):

    main.app.state.rebuilding = True
    main.app.state.rebuild_status = "running"

    response = client.post(
        "/ask",
        json={"question": "Concert a Nancy"}
    )

    assert response.status_code == 200

    mock_chain.invoke.assert_called_once()


# ============================================================
# Documentation OpenAPI
# ============================================================

def test_openapi_routes(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "get" in paths["/health"]
    assert "post" in paths["/ask"]
    assert "post" in paths["/rebuild"]


def test_swagger_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200
    assert "Swagger UI" in response.text