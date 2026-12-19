"""
RagLLM - Service de reconstruction de la base vectorielle.

Orchestration du pipeline Open Agenda dans un
repertoire temporaire, sans modifier la base active
pendant la reconstruction.
"""

import logging
import os
import subprocess
import sys
import tempfile
import shutil
import threading

from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from src.retriever import create_retriever
from src.rag_chain import create_rag_chain


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger(__name__)
ACTIVE_INDEX_DIR = ROOT_DIR / os.getenv(
    "FAISS_INDEX_PATH",
    "vectorstore/faiss"
)

BACKUP_INDEX_DIR = ACTIVE_INDEX_DIR.with_name(
    ACTIVE_INDEX_DIR.name + "_backup"
)

REBUILD_LOCK = threading.Lock()

PIPELINE = [
    "collect_events.py",
    "preprocess_events.py",
    "chunk_events.py",
    "vectorize_chunks.py",
    "build_faiss_index.py"
]


def run_pipeline(data_dir: Path, index_dir: Path):
    """Execute les scripts dans un environnement isole."""

    env = os.environ.copy()

    env["RAG_DATA_PATH"] = str(data_dir.resolve())
    env["FAISS_INDEX_PATH"] = str(index_dir.resolve())
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    for script in PIPELINE:

        script_path = ROOT_DIR / "scripts" / script

        logger.info("Execution : %s", script)

        start = perf_counter()

        subprocess.run(
            [sys.executable, str(script_path)],
            cwd=ROOT_DIR,
            env=env,
            check=True
        )

        logger.info(
            "%s termine en %.2f secondes.",
            script,
            perf_counter() - start
        )


def prepare_rebuild(workspace: Path):
    """
    Reconstruit et valide une nouvelle base vectorielle.

    Retourne la nouvelle chaine RAG et les chemins
    des fichiers generes.
    """

    start = perf_counter()

    data_dir = workspace / "data"
    index_dir = workspace / "faiss"

    logger.info("Debut de la reconstruction.")

    run_pipeline(data_dir, index_dir)

    logger.info("Chargement du nouvel index FAISS.")

    retriever = create_retriever(
        index_dir=index_dir
    )

    if retriever.index.ntotal == 0:
        raise ValueError("Le nouvel index est vide.")

    rag_chain = create_rag_chain(
        retriever=retriever
    )

    logger.info(
        "Nouvel index valide : %s vecteurs.",
        retriever.index.ntotal
    )

    logger.info(
        "Reconstruction preparee en %.2f secondes.",
        perf_counter() - start
    )

    return rag_chain, data_dir, index_dir

def recover_index():
    """
    Restaure l'ancien index si une interruption
    est survenue pendant son remplacement.
    """

    if BACKUP_INDEX_DIR.exists():

        if not ACTIVE_INDEX_DIR.exists():

            logger.warning(
                "Restauration de l'index precedent."
            )

            BACKUP_INDEX_DIR.rename(ACTIVE_INDEX_DIR)

        else:

            logger.info(
                "Suppression de l'ancienne sauvegarde."
            )

            shutil.rmtree(BACKUP_INDEX_DIR)


def activate_index(new_index_dir: Path):
    """
    Remplace l'index actif par le nouvel index valide.

    Restaure l'ancien index en cas d'echec
    pendant le remplacement.
    """

    required_files = [
        "index.faiss",
        "metadata.json"
    ]

    for filename in required_files:

        if not (new_index_dir / filename).is_file():

            raise FileNotFoundError(
                f"Fichier manquant : {filename}"
            )

    ACTIVE_INDEX_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    recover_index()

    had_previous_index = ACTIVE_INDEX_DIR.exists()

    if had_previous_index:

        logger.info("Sauvegarde de l'index actif.")

        ACTIVE_INDEX_DIR.rename(BACKUP_INDEX_DIR)

    try:

        logger.info("Installation du nouvel index.")

        new_index_dir.rename(ACTIVE_INDEX_DIR)

    except Exception:

        logger.error(
            "Echec de l'installation du nouvel index."
        )

        if had_previous_index:

            BACKUP_INDEX_DIR.rename(ACTIVE_INDEX_DIR)

            logger.info("Ancien index restaure.")

        raise

    if BACKUP_INDEX_DIR.exists():

        try:

            shutil.rmtree(BACKUP_INDEX_DIR)

        except OSError:

            logger.warning(
                "Impossible de supprimer la sauvegarde."
            )

    logger.info("Nouvel index FAISS installe.")


def rebuild_vectorstore():
    """
    Reconstruit la base vectorielle et retourne
    la nouvelle chaine RAG.
    """

    start = perf_counter()

    ACTIVE_INDEX_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        prefix="rebuild_",
        dir=ACTIVE_INDEX_DIR.parent
    ) as temp_dir:

        workspace = Path(temp_dir)

        rag_chain, data_dir, index_dir = prepare_rebuild(
            workspace
        )

        activate_index(index_dir)

    logger.info(
        "Reconstruction terminee en %.2f secondes.",
        perf_counter() - start
    )

    return rag_chain