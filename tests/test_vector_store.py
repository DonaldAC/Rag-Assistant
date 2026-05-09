"""Unit tests for VectorStoreManager."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest
from langchain_core.documents import Document


# ------------------------------------------------------------------ #
# Helpers                                                              #
# ------------------------------------------------------------------ #

def _make_doc(content: str, source: str = "test.txt", chunk: int = 0) -> Document:
    return Document(
        page_content=content,
        metadata={"source": source, "chunk_index": chunk},
    )


# ------------------------------------------------------------------ #
# Fixtures                                                             #
# ------------------------------------------------------------------ #

@pytest.fixture(autouse=True)
def patch_hf_embeddings():
    """Prevent real model downloads during tests."""
    with patch("core.vector_store.HuggingFaceEmbeddings") as mock_cls:
        mock_instance = MagicMock()
        mock_cls.return_value = mock_instance
        mock_instance.embed_documents.return_value = [[0.1, 0.2, 0.3]]
        mock_instance.embed_query.return_value = [0.1, 0.2, 0.3]
        yield mock_instance


@pytest.fixture
def vs_manager(tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "faiss_index_dir", tmp_path / "faiss_index")
    (tmp_path / "faiss_index").mkdir(parents=True, exist_ok=True)

    from core.vector_store import VectorStoreManager
    return VectorStoreManager()


# ------------------------------------------------------------------ #
# index_exists                                                         #
# ------------------------------------------------------------------ #

def test_index_not_exists_initially(vs_manager):
    assert vs_manager.index_exists() is False


# ------------------------------------------------------------------ #
# add_documents                                                        #
# ------------------------------------------------------------------ #

@patch("core.vector_store.FAISS")
def test_add_documents_creates_store(mock_faiss_cls, vs_manager):
    mock_store = MagicMock()
    mock_faiss_cls.from_documents.return_value = mock_store

    docs = [_make_doc("Hello world", chunk=0)]
    vs_manager.add_documents(docs)

    mock_faiss_cls.from_documents.assert_called_once()
    mock_store.save_local.assert_called_once()


@patch("core.vector_store.FAISS")
def test_add_documents_extends_existing_store(mock_faiss_cls, vs_manager):
    mock_store = MagicMock()
    mock_faiss_cls.from_documents.return_value = mock_store
    vs_manager._store = mock_store  # pre-set an existing store

    docs = [_make_doc("Extra chunk", chunk=1)]
    vs_manager.add_documents(docs)

    mock_store.add_documents.assert_called_once_with(docs)


def test_add_empty_list_is_noop(vs_manager):
    # Should not raise
    vs_manager.add_documents([])
    assert vs_manager._store is None


# ------------------------------------------------------------------ #
# similarity_search                                                    #
# ------------------------------------------------------------------ #

def test_similarity_search_raises_if_no_store(vs_manager):
    with pytest.raises(RuntimeError, match="empty"):
        vs_manager.similarity_search("some query")


@patch("core.vector_store.FAISS")
def test_similarity_search_returns_docs(mock_faiss_cls, vs_manager):
    expected = [_make_doc("Result chunk")]
    mock_store = MagicMock()
    mock_store.similarity_search.return_value = expected
    vs_manager._store = mock_store

    results = vs_manager.similarity_search("query", k=1)
    assert results == expected
    mock_store.similarity_search.assert_called_once()


# ------------------------------------------------------------------ #
# chunk_count                                                          #
# ------------------------------------------------------------------ #

def test_chunk_count_zero_when_no_store(vs_manager):
    assert vs_manager.chunk_count() == 0


def test_chunk_count_reflects_store_size(vs_manager):
    mock_store = MagicMock()
    mock_store.docstore._dict = {"a": "x", "b": "y"}
    vs_manager._store = mock_store
    assert vs_manager.chunk_count() == 2


# ------------------------------------------------------------------ #
# as_retriever                                                         #
# ------------------------------------------------------------------ #

def test_as_retriever_raises_if_no_store(vs_manager):
    with pytest.raises(RuntimeError):
        vs_manager.as_retriever()


def test_as_retriever_delegates_to_faiss(vs_manager):
    mock_store = MagicMock()
    vs_manager._store = mock_store
    vs_manager.as_retriever()
    mock_store.as_retriever.assert_called_once()


# ------------------------------------------------------------------ #
# save / load                                                          #
# ------------------------------------------------------------------ #

def test_save_raises_if_no_store(vs_manager):
    with pytest.raises(RuntimeError, match="No vector store"):
        vs_manager.save()


@patch("core.vector_store.FAISS")
def test_load_raises_if_no_index_file(mock_faiss_cls, vs_manager):
    with pytest.raises(FileNotFoundError):
        vs_manager.load()
