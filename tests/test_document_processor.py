"""Unit tests for DocumentProcessor."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.document_processor import DocumentProcessor


# ------------------------------------------------------------------ #
# Fixtures                                                             #
# ------------------------------------------------------------------ #

@pytest.fixture
def processor():
    return DocumentProcessor()


@pytest.fixture
def tmp_txt_file(tmp_path: Path) -> Path:
    """Create a small plain-text file for testing."""
    content = textwrap.dedent("""\
        The quick brown fox jumps over the lazy dog.
        LangChain makes building LLM applications straightforward.
        FAISS is an efficient similarity search library by Facebook AI.
    """)
    p = tmp_path / "sample.txt"
    p.write_text(content, encoding="utf-8")
    return p


# ------------------------------------------------------------------ #
# process_file                                                         #
# ------------------------------------------------------------------ #

def test_process_file_returns_chunks(processor, tmp_txt_file):
    chunks = processor.process_file(tmp_txt_file)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.page_content  # non-empty
        assert "source" in chunk.metadata
        assert "chunk_index" in chunk.metadata


def test_process_file_source_metadata(processor, tmp_txt_file):
    chunks = processor.process_file(tmp_txt_file)
    assert all(c.metadata["source"] == tmp_txt_file.name for c in chunks)


def test_process_file_unsupported_extension(processor, tmp_path):
    bad_file = tmp_path / "data.xlsx"
    bad_file.write_bytes(b"fake xlsx content")
    with pytest.raises(ValueError, match="Unsupported file type"):
        processor.process_file(bad_file)


def test_process_file_chunk_indices_sequential(processor, tmp_txt_file):
    chunks = processor.process_file(tmp_txt_file)
    indices = [c.metadata["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))


# ------------------------------------------------------------------ #
# Metadata persistence                                                 #
# ------------------------------------------------------------------ #

def test_save_and_load_metadata(processor, tmp_path, monkeypatch):
    # Redirect metadata_dir to tmp_path
    from config import settings
    monkeypatch.setattr(settings, "metadata_dir", tmp_path)

    doc_id = "abc123"
    meta = {"id": doc_id, "name": "test.txt", "chunks": 5}
    processor.save_metadata(doc_id, meta)

    loaded = processor.load_metadata(doc_id)
    assert loaded == meta


def test_load_metadata_missing_returns_none(processor, tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "metadata_dir", tmp_path)
    assert processor.load_metadata("nonexistent") is None


def test_list_saved_documents(processor, tmp_path, monkeypatch):
    from config import settings
    monkeypatch.setattr(settings, "metadata_dir", tmp_path)

    for i in range(3):
        processor.save_metadata(f"id{i}", {"id": f"id{i}", "name": f"doc{i}.txt"})

    docs = processor.list_saved_documents()
    assert len(docs) == 3


# ------------------------------------------------------------------ #
# Document ID                                                          #
# ------------------------------------------------------------------ #

def test_get_document_id_is_stable(processor):
    id1 = processor.get_document_id("report.pdf")
    id2 = processor.get_document_id("report.pdf")
    assert id1 == id2


def test_get_document_id_differs_for_different_names(processor):
    assert processor.get_document_id("a.pdf") != processor.get_document_id("b.pdf")


# ------------------------------------------------------------------ #
# process_upload (mocked)                                              #
# ------------------------------------------------------------------ #

def test_process_upload_delegates_to_process_file(processor, tmp_txt_file, monkeypatch):
    # Simulate a Streamlit UploadedFile
    mock_upload = MagicMock()
    mock_upload.read.return_value = tmp_txt_file.read_bytes()

    from config import settings
    monkeypatch.setattr(settings, "data_dir", tmp_txt_file.parent)

    chunks = processor.process_upload(mock_upload, tmp_txt_file.name)
    assert len(chunks) >= 1
