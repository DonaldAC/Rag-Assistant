"""Document loading and chunking logic."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import IO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    TextLoader,
    CSVLoader
)

from config import settings

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}


class DocumentProcessor:
    """Handles loading files from disk/upload and splitting them into chunks."""

    def __init__(self):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
        )

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def process_file(self, file_path: str | Path) -> list[Document]:
        """Load a file from disk, split into chunks and attach metadata."""
        path = Path(file_path)
        self._validate_extension(path)
        raw_docs = self._load(path)
        chunks = self._split(raw_docs)
        chunks = self._attach_metadata(chunks, source=path.name)
        logger.info("Processed '%s' → %d chunks", path.name, len(chunks))
        return chunks

    def process_upload(self, uploaded_file: IO, filename: str) -> list[Document]:
        """
        Process a Streamlit UploadedFile object.
        Writes the bytes to a temp path then delegates to process_file.
        """
        suffix = Path(filename).suffix.lower()
        self._validate_extension(Path(filename))

        tmp_path = settings.data_dir / f"_tmp_{filename}"
        try:
            tmp_path.write_bytes(uploaded_file.read())
            return self.process_file(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def get_document_id(self, filename: str) -> str:
        """Return a stable document ID based on the filename."""
        return hashlib.md5(filename.encode()).hexdigest()

    def save_metadata(self, doc_id: str, metadata: dict) -> None:
        """Persist document metadata to disk."""
        meta_path = settings.metadata_dir / f"{doc_id}.json"
        meta_path.write_text(json.dumps(metadata, indent=2))

    def load_metadata(self, doc_id: str) -> dict | None:
        """Load previously saved metadata, or None if not found."""
        meta_path = settings.metadata_dir / f"{doc_id}.json"
        if not meta_path.exists():
            return None
        return json.loads(meta_path.read_text())

    def list_saved_documents(self) -> list[dict]:
        """Return all metadata entries from the metadata cache."""
        docs = []
        for meta_file in settings.metadata_dir.glob("*.json"):
            try:
                docs.append(json.loads(meta_file.read_text()))
            except json.JSONDecodeError:
                logger.warning("Corrupt metadata file: %s", meta_file)
        return docs

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _validate_extension(self, path: Path) -> None:
        if path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {_SUPPORTED_EXTENSIONS}"
            )

    def _load(self, path: Path) -> list[Document]:
        ext = path.suffix.lower()
        loaders = {
            ".pdf": lambda p: PyPDFLoader(str(p)).load(),
            ".docx": lambda p: Docx2txtLoader(str(p)).load(),
            ".txt": lambda p: TextLoader(str(p), encoding="utf-8").load(),
            ".md": lambda p: TextLoader(str(p), encoding="utf-8").load(),
            ".csv": lambda p: CSVLoader(str(p)).load(),
        }
        if ext not in loaders:
            raise ValueError(f"Unsupported file type '{ext}'")
        return loaders[ext](path)

    def _split(self, docs: list[Document]) -> list[Document]:
        return self._splitter.split_documents(docs)

    @staticmethod
    def _attach_metadata(chunks: list[Document], source: str) -> list[Document]:
        for i, chunk in enumerate(chunks):
            chunk.metadata.setdefault("source", source)
            chunk.metadata["chunk_index"] = i
        return chunks
    
    def delete_metadata(self, doc_id: str) -> None:
        """Remove a document's metadata file."""
        meta_path = settings.metadata_dir / f"{doc_id}.json"
        meta_path.unlink(missing_ok=True)
        
