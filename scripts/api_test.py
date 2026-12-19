"""
RagLLM - Tests fonctionnels de l'API REST.

Execution :
    python scripts/api_test.py

Avec reconstruction complete :
    python scripts/api_test.py --rebuild
"""

import argparse
import time

import httpx


BASE_URL = "http://127.0.0.1:8000"

QUESTION = (
    "Quels concerts sont prévus prochainement à Nancy ?"
)


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert data["rag_ready"] is True

    print("[OK] GET /health")

    return data


def test_ask(client):

    response = client.post(
        "/ask",
        json={"question": QUESTION}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == QUESTION
    assert data["answer"].strip()
    assert isinstance(data["sources"], list)
    assert data["response_time"] >= 0

    print("[OK] POST /ask")

    print("\nQuestion :")
    print(data["question"])

    print("\nReponse :")
    print(data["answer"])

    print("\nSources recuperees :")

    for source in data["sources"]:

        print(
            f"- {source['title']} "
            f"({source['city']})"
        )

    print(
        f"\nTemps de reponse : "
        f"{data['response_time']:.3f} s"
    )


def test_invalid_requests(client):

    invalid_payloads = [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": None},
        {"question": 123},
        {"question": "a" * 2001}
    ]

    for payload in invalid_payloads:

        response = client.post(
            "/ask",
            json=payload
        )

        assert response.status_code == 422

    print(
        f"[OK] Requetes invalides : "
        f"{len(invalid_payloads)}/"
        f"{len(invalid_payloads)}"
    )


def test_documentation(client):

    response = client.get("/docs")

    assert response.status_code == 200

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    assert "get" in paths["/health"]
    assert "post" in paths["/ask"]
    assert "post" in paths["/rebuild"]

    print("[OK] Documentation Swagger et OpenAPI")


def test_rebuild(client):

    print("\n--- Reconstruction complete ---")

    health = test_health(client)

    assert health["rebuilding"] is False

    response = client.post("/rebuild")

    assert response.status_code == 202
    assert response.json()["status"] == "accepted"

    print("[OK] POST /rebuild : HTTP 202")

    response = client.post("/rebuild")

    assert response.status_code == 409

    print("[OK] Reconstruction simultanee refusee")

    health = test_health(client)

    assert health["rebuilding"] is True
    assert health["rebuild_status"] == "running"

    print("[OK] Reconstruction en cours")

    print("\nVerification du RAG pendant le rebuild :")

    test_ask(client)

    print("\nAttente de la fin de la reconstruction...")

    start = time.perf_counter()
    timeout = 3 * 60 * 60

    while True:

        elapsed = time.perf_counter() - start

        if elapsed > timeout:

            raise TimeoutError(
                "Delai maximal de surveillance depasse."
            )

        response = client.get("/health")

        response.raise_for_status()

        data = response.json()

        if not data["rebuilding"]:

            assert data["rebuild_status"] == "success"
            assert data["rag_ready"] is True
            assert data["rebuild_duration"] is not None

            print("\n[OK] Reconstruction terminee")

            print(
                f"Duree : "
                f"{data['rebuild_duration']:.2f} s"
            )

            break

        print(
            f"Reconstruction en cours : "
            f"{elapsed / 60:.1f} minutes"
        )

        time.sleep(30)

    print("\nVerification du RAG apres reconstruction :")

    test_ask(client)


def main():

    parser = argparse.ArgumentParser(
        description="Tests fonctionnels de l'API RAG"
    )

    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Executer une reconstruction complete"
    )

    args = parser.parse_args()

    start = time.perf_counter()

    print("=" * 60)
    print("RagLLM - Tests fonctionnels API")
    print("=" * 60)

    with httpx.Client(
        base_url=BASE_URL,
        timeout=120
    ) as client:

        test_health(client)
        test_ask(client)
        test_invalid_requests(client)
        test_documentation(client)

        if args.rebuild:

            test_rebuild(client)

        else:

            print(
                "\n[SKIP] Reconstruction complete "
                "(option --rebuild non activee)"
            )

    print("\n" + "=" * 60)
    print("[SUCCESS] Tous les tests executes sont valides")

    print(
        f"Temps total : "
        f"{time.perf_counter() - start:.2f} secondes"
    )

    print("=" * 60)


if __name__ == "__main__":

    main()