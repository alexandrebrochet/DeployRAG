"""
RagLLM - Tests du service de reconstruction.

Les fichiers sont manipules dans des repertoires
temporaires. Aucun appel Open Agenda, Mistral
ou calcul d'embeddings n'est effectue.
"""

import subprocess
import sys

from pathlib import Path
from unittest.mock import Mock

import pytest

from api import rebuild


@pytest.fixture
def index_paths(tmp_path, monkeypatch):

    active = tmp_path / "faiss"
    backup = tmp_path / "faiss_backup"
    new = tmp_path / "new_faiss"

    monkeypatch.setattr(
        rebuild,
        "ACTIVE_INDEX_DIR",
        active
    )

    monkeypatch.setattr(
        rebuild,
        "BACKUP_INDEX_DIR",
        backup
    )

    return active, backup, new


def create_fake_index(directory, content):

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    (directory / "index.faiss").write_bytes(
        content.encode("utf-8")
    )

    (directory / "metadata.json").write_text(
        content,
        encoding="utf-8"
    )


# ============================================================
# Execution du pipeline
# ============================================================

def test_pipeline_execution(tmp_path, monkeypatch):

    run_mock = Mock()

    monkeypatch.setattr(
        rebuild.subprocess,
        "run",
        run_mock
    )

    data_dir = tmp_path / "data"
    index_dir = tmp_path / "faiss"

    rebuild.run_pipeline(data_dir, index_dir)

    assert run_mock.call_count == 5

    executed_scripts = [
        Path(call.args[0][1]).name
        for call in run_mock.call_args_list
    ]

    assert executed_scripts == rebuild.PIPELINE

    for call in run_mock.call_args_list:

        assert call.args[0][0] == sys.executable
        assert call.kwargs["check"] is True

        env = call.kwargs["env"]

        assert env["RAG_DATA_PATH"] == str(
            data_dir.resolve()
        )

        assert env["FAISS_INDEX_PATH"] == str(
            index_dir.resolve()
        )


def test_pipeline_stops_on_failure(
    tmp_path,
    monkeypatch
):

    run_mock = Mock(
        side_effect=[
            None,
            subprocess.CalledProcessError(
                1,
                "preprocess_events.py"
            )
        ]
    )

    monkeypatch.setattr(
        rebuild.subprocess,
        "run",
        run_mock
    )

    with pytest.raises(subprocess.CalledProcessError):

        rebuild.run_pipeline(
            tmp_path / "data",
            tmp_path / "faiss"
        )

    assert run_mock.call_count == 2


# ============================================================
# Preparation du nouvel index
# ============================================================

def test_prepare_rebuild(tmp_path, monkeypatch):

    pipeline_mock = Mock()

    retriever = Mock()
    retriever.index.ntotal = 100

    chain = Mock()

    retriever_mock = Mock(return_value=retriever)
    chain_mock = Mock(return_value=chain)

    monkeypatch.setattr(
        rebuild,
        "run_pipeline",
        pipeline_mock
    )

    monkeypatch.setattr(
        rebuild,
        "create_retriever",
        retriever_mock
    )

    monkeypatch.setattr(
        rebuild,
        "create_rag_chain",
        chain_mock
    )

    result, data_dir, index_dir = (
        rebuild.prepare_rebuild(tmp_path)
    )

    assert result is chain
    assert data_dir == tmp_path / "data"
    assert index_dir == tmp_path / "faiss"

    pipeline_mock.assert_called_once_with(
        data_dir,
        index_dir
    )

    retriever_mock.assert_called_once_with(
        index_dir=index_dir
    )

    chain_mock.assert_called_once_with(
        retriever=retriever
    )


def test_prepare_rebuild_empty_index(
    tmp_path,
    monkeypatch
):

    retriever = Mock()
    retriever.index.ntotal = 0

    chain_mock = Mock()

    monkeypatch.setattr(
        rebuild,
        "run_pipeline",
        Mock()
    )

    monkeypatch.setattr(
        rebuild,
        "create_retriever",
        Mock(return_value=retriever)
    )

    monkeypatch.setattr(
        rebuild,
        "create_rag_chain",
        chain_mock
    )

    with pytest.raises(ValueError):

        rebuild.prepare_rebuild(tmp_path)

    chain_mock.assert_not_called()


# ============================================================
# Activation du nouvel index
# ============================================================

def test_activate_index(index_paths):

    active, backup, new = index_paths

    create_fake_index(active, "ancien")
    create_fake_index(new, "nouveau")

    rebuild.activate_index(new)

    assert active.exists()
    assert not backup.exists()
    assert not new.exists()

    assert (
        active / "index.faiss"
    ).read_bytes() == b"nouveau"

    assert (
        active / "metadata.json"
    ).read_text(encoding="utf-8") == "nouveau"


def test_activate_without_previous_index(index_paths):

    active, backup, new = index_paths

    create_fake_index(new, "nouveau")

    rebuild.activate_index(new)

    assert active.exists()
    assert not backup.exists()

    assert (
        active / "index.faiss"
    ).read_bytes() == b"nouveau"


@pytest.mark.parametrize(
    "missing_file",
    [
        "index.faiss",
        "metadata.json"
    ]
)
def test_activate_missing_file(
    index_paths,
    missing_file
):

    active, backup, new = index_paths

    create_fake_index(active, "ancien")
    create_fake_index(new, "nouveau")

    (new / missing_file).unlink()

    with pytest.raises(FileNotFoundError):

        rebuild.activate_index(new)

    assert (
        active / "index.faiss"
    ).read_bytes() == b"ancien"

    assert (
        active / "metadata.json"
    ).read_text(encoding="utf-8") == "ancien"

    assert not backup.exists()


def test_activate_restores_previous_index(
    index_paths,
    monkeypatch
):

    active, backup, new = index_paths

    create_fake_index(active, "ancien")
    create_fake_index(new, "nouveau")

    original_rename = Path.rename

    def failing_rename(self, target):

        if self == new:

            raise OSError(
                "Erreur simulee pendant le renommage"
            )

        return original_rename(self, target)

    monkeypatch.setattr(
        Path,
        "rename",
        failing_rename
    )

    with pytest.raises(OSError):

        rebuild.activate_index(new)

    assert active.exists()
    assert not backup.exists()

    assert (
        active / "index.faiss"
    ).read_bytes() == b"ancien"

    assert (
        active / "metadata.json"
    ).read_text(encoding="utf-8") == "ancien"


# ============================================================
# Recuperation apres interruption
# ============================================================

def test_recover_missing_active_index(index_paths):

    active, backup, new = index_paths

    create_fake_index(backup, "ancien")

    rebuild.recover_index()

    assert active.exists()
    assert not backup.exists()

    assert (
        active / "index.faiss"
    ).read_bytes() == b"ancien"


def test_recover_existing_active_index(index_paths):

    active, backup, new = index_paths

    create_fake_index(active, "nouveau")
    create_fake_index(backup, "ancien")

    rebuild.recover_index()

    assert active.exists()
    assert not backup.exists()

    assert (
        active / "index.faiss"
    ).read_bytes() == b"nouveau"


def test_recover_without_backup(index_paths):

    active, backup, new = index_paths

    create_fake_index(active, "ancien")

    rebuild.recover_index()

    assert active.exists()
    assert not backup.exists()


# ============================================================
# Reconstruction globale
# ============================================================

def test_rebuild_vectorstore(
    index_paths,
    monkeypatch
):

    active, backup, new = index_paths

    create_fake_index(active, "ancien")

    chain = Mock()
    workspaces = []

    def fake_prepare(workspace):

        workspaces.append(workspace)

        data_dir = workspace / "data"
        index_dir = workspace / "faiss"

        create_fake_index(index_dir, "nouveau")

        return chain, data_dir, index_dir

    monkeypatch.setattr(
        rebuild,
        "prepare_rebuild",
        fake_prepare
    )

    result = rebuild.rebuild_vectorstore()

    assert result is chain

    assert (
        active / "index.faiss"
    ).read_bytes() == b"nouveau"

    assert not backup.exists()
    assert len(workspaces) == 1
    assert not workspaces[0].exists()


def test_rebuild_failure_preserves_index(
    index_paths,
    monkeypatch
):

    active, backup, new = index_paths

    create_fake_index(active, "ancien")

    workspaces = []

    def failing_prepare(workspace):

        workspaces.append(workspace)

        raise RuntimeError(
            "Erreur simulee de reconstruction"
        )

    monkeypatch.setattr(
        rebuild,
        "prepare_rebuild",
        failing_prepare
    )

    with pytest.raises(RuntimeError):

        rebuild.rebuild_vectorstore()

    assert (
        active / "index.faiss"
    ).read_bytes() == b"ancien"

    assert (
        active / "metadata.json"
    ).read_text(encoding="utf-8") == "ancien"

    assert not backup.exists()
    assert len(workspaces) == 1
    assert not workspaces[0].exists()