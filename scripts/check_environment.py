
"""
RagLLM - Puls-Events

Verification automatisee de l'environnement
de developpement.

Execution :
    python scripts/check_environment.py
"""

import sys
import platform

from importlib.metadata import version
from pathlib import Path

import faiss
import numpy as np
import torch

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from mistralai.client import Mistral
from fastapi import FastAPI


def check_python():
    """Verification de la version Python."""

    print("\n--- Python ---")

    print(f"Version : {platform.python_version()}")
    print(f"Executable : {sys.executable}")
    print(f"Systeme : {platform.platform()}")

    if sys.version_info < (3, 12):
        raise RuntimeError("Python 3.12 minimum requis")

    print("[OK] Version Python compatible")


def check_packages():
    """Affichage des versions des dependances."""

    print("\n--- Bibliotheques ---")

    packages = [
        "torch",
        "numpy",
        "pandas",
        "faiss-cpu",
        "langchain",
        "langchain-core",
        "langchain-huggingface",
        "langchain-mistralai",
        "langchain-text-splitters",
        "mistralai",
        "sentence-transformers",
        "transformers",
        "fastapi",
        "uvicorn",
        "pydantic",
        "python-dotenv",
        "requests",
        "beautifulsoup4",
        "pytest",
        "pytest-cov",
        "httpx",
    ]

    for package in packages:
        print(f"[OK] {package}: {version(package)}")


def check_torch():
    """Verification du moteur PyTorch."""

    print("\n--- PyTorch ---")

    print(f"Version : {torch.__version__}")
    print(f"CUDA disponible : {torch.cuda.is_available()}")

    tensor = torch.tensor([1.0, 2.0, 3.0])

    assert tensor.sum().item() == 6.0

    print("[OK] Calcul PyTorch fonctionnel")


def check_faiss():
    """Verification de l'indexation vectorielle."""

    print("\n--- FAISS ---")

    vectors = np.array(
        [
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

    index = faiss.IndexFlatIP(3)
    index.add(vectors)

    query = np.array(
        [[1, 0, 0]],
        dtype=np.float32,
    )

    scores, indices = index.search(query, 1)

    assert index.ntotal == 3
    assert indices[0][0] == 0
    assert np.isclose(scores[0][0], 1.0)

    print(f"Nombre de vecteurs : {index.ntotal}")
    print(f"Meilleure similarite : {scores[0][0]}")

    print("[OK] Indexation FAISS")
    print("[OK] Recherche vectorielle")


def check_langchain():
    """Verification des composants LangChain."""

    print("\n--- LangChain ---")

    document = Document(
        page_content="Concert de jazz a Nancy",
        metadata={
            "city": "Nancy",
            "category": "Concert",
        },
    )

    assert document.metadata["city"] == "Nancy"

    print("[OK] LangChain Document")
    print("[OK] HuggingFaceEmbeddings")
    print("[OK] ChatMistralAI")
    print("[OK] Mistral SDK")


def check_fastapi():
    """Verification de FastAPI."""

    print("\n--- FastAPI ---")

    app = FastAPI(title="RagLLM")

    assert app.title == "RagLLM"

    print("[OK] Initialisation FastAPI")


def check_configuration():
    """Verification de la configuration locale."""

    print("\n--- Configuration ---")

    root_dir = Path(__file__).resolve().parents[1]
    env_file = root_dir / ".env"

    if env_file.exists():
        load_dotenv(env_file)
        print("[OK] Fichier .env present")
    else:
        print("[WARNING] Fichier .env absent")

    print("[INFO] Aucun appel API payant effectue")


def main():

    print("=" * 60)
    print("RagLLM - Verification de l'environnement")
    print("=" * 60)

    check_python()
    check_packages()
    check_torch()
    check_faiss()
    check_langchain()
    check_fastapi()
    check_configuration()

    print("\n" + "=" * 60)
    print("[SUCCESS] Environnement valide")
    print("=" * 60)


if __name__ == "__main__":
    main()
