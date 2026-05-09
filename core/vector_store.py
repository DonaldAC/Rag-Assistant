"""FAISS vector store: build, persist, load, and search."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import settings

logger = logging.getLogger(__name__)

_INDEX_FILE = "index.faiss"
_PKL_FILE = "index.pkl"


class VectorStoreManager:
    """Thin wrapper around a FAISS vector store with persistence helpers."""

    def __init__(self):
        self._embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self._store: FAISS | None = None

    # ------------------------------------------------------------------ #
    # Persistence                                                        #
    # ------------------------------------------------------------------ #

    @property
    def index_path(self) -> Path:
        return settings.faiss_index_dir

    def index_exists(self) -> bool:
        return (self.index_path / _INDEX_FILE).exists()

    def save(self) -> None:
        if self._store is None:
            raise RuntimeError("No vector store to save — add documents first.")
        self._store.save_local(str(self.index_path))
        logger.info("Vector store saved to '%s'", self.index_path)

    def load(self) -> None:
        if not self.index_exists():
            raise FileNotFoundError(
                f"No FAISS index found at '{self.index_path}'. "
                "Add documents first."
            )
        self._store = FAISS.load_local(
            str(self.index_path),
            self._embeddings,
            allow_dangerous_deserialization=True,
        )
        logger.info("Vector store loaded from '%s'", self.index_path)

    # ------------------------------------------------------------------ #
    # Indexing                                                             #
    # ------------------------------------------------------------------ #

    def add_documents(self, chunks: list[Document]) -> None:
        """Add chunks to the store (creates or extends the index)."""
        if not chunks:
            return
        if self._store is None:
            self._store = FAISS.from_documents(chunks, self._embeddings)
            logger.info("Created new FAISS index with %d chunks.", len(chunks))
        else:
            self._store.add_documents(chunks)
            logger.info("Added %d chunks to existing index.", len(chunks))
        self.save()

    def delete_document(self, source: str) -> int:
        """Remove all chunks from a given source file. Returns removed count."""
        if self._store is None:
            return 0
        all_docs = self._store.docstore._dict  # internal dict {id: Document}
        ids_to_remove = [
            doc_id
            for doc_id, doc in all_docs.items()
            if doc.metadata.get("source") == source
        ]
        if ids_to_remove:
            self._store.delete(ids_to_remove)
            self.save()
            logger.info("Removed %d chunks for source '%s'.", len(ids_to_remove), source)
        return len(ids_to_remove)

    # ------------------------------------------------------------------ #
    # Search                                                               #
    # ------------------------------------------------------------------ #

    def similarity_search(self, query: str, k: int | None = None) -> list[Document]:
        self._ensure_loaded()
        return self._store.similarity_search(query, k=k or settings.top_k)

    def similarity_search_with_scores(
        self, query: str, k: int | None = None
    ) -> list[tuple[Document, float]]:
        self._ensure_loaded()
        return self._store.similarity_search_with_relevance_scores(
            query, k=k or settings.top_k
        )

    def as_retriever(self, **kwargs):
        """Return a LangChain-compatible retriever."""
        self._ensure_loaded()
        search_kwargs = {"k": settings.top_k, **kwargs}
        return self._store.as_retriever(search_kwargs=search_kwargs)

    # ------------------------------------------------------------------ #
    # Stats                                                                #
    # ------------------------------------------------------------------ #

    def chunk_count(self) -> int:
        if self._store is None:
            return 0
        return len(self._store.docstore._dict)

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _ensure_loaded(self) -> None:
        if self._store is None:
            if self.index_exists():
                self.load()
            else:
                raise RuntimeError(
                    "Vector store is empty. Upload documents first."
                )
