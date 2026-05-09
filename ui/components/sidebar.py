"""Sidebar: file upload + settings widgets."""

from __future__ import annotations

import streamlit as st

from config import settings
from core.document_processor import DocumentProcessor
from core.vector_store import VectorStoreManager


def render_sidebar(
    processor: DocumentProcessor,
    vs_manager: VectorStoreManager,
) -> dict:
    """
    Render the sidebar and return a dict of user-selected settings.
    Side-effects: may add documents to the vector store.
    """
    st.sidebar.title("RAG Assistant")
    st.sidebar.markdown("---")

    # ---- File upload -------------------------------------------------- #
    st.sidebar.subheader("Upload Documents")
    uploaded_files = st.sidebar.file_uploader(
        "PDF, DOCX, CSV, or TXT",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if uploaded_files:
        for uf in uploaded_files:
            doc_id = processor.get_document_id(uf.name)
            existing = processor.load_metadata(doc_id)
            if existing:
                st.sidebar.info(f"Already indexed: **{uf.name}**")
                continue
            with st.sidebar.status(f"Indexing {uf.name}…"):
                chunks = processor.process_upload(uf, uf.name)
                vs_manager.add_documents(chunks)
                st.session_state["invalidate_chain"] = True # invalidate chain cache
                processor.save_metadata(
                    doc_id,
                    {
                        "id": doc_id,
                        "name": uf.name,
                        "chunks": len(chunks),
                        "size_bytes": uf.size,
                    },
                )
            st.sidebar.success(f"Indexed **{uf.name}** ({len(chunks)} chunks)")

    st.sidebar.markdown("---")

    # ---- Model settings ----------------------------------------------- #
    st.sidebar.subheader("Settings")
    top_k = st.sidebar.slider(
        "Chunks retrieved (top-k)",
        min_value=1,
        max_value=10,
        value=settings.top_k,
    )
    settings.top_k = top_k # update global settings for use in chains

    memory_type = st.sidebar.radio(
        "Memory strategy",
        options=["buffer", "summary"],
        index=0 if settings.memory_type == "buffer" else 1,
    )
    chain_type = st.sidebar.selectbox(
        "Chain type",
        options=["standard_rag", "sequential"],
        format_func=lambda x: "Standard RAG" if x == "standard_rag" else "Sequential",
    )

    st.sidebar.markdown("---")

    # ---- Clear memory ------------------------------------------------- #
    if st.sidebar.button("Clear conversation"):
        st.session_state["clear_memory"] = True

    # ---- Index stats -------------------------------------------------- #
    chunk_count = vs_manager.chunk_count()
    st.sidebar.caption(f"Vector store: **{chunk_count}** chunks indexed")

    return {
        "top_k": top_k,
        "memory_type": memory_type,
        "chain_type": chain_type,
    }
