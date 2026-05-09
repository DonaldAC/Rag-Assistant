"""Document library tab — lists indexed documents with delete option."""

from __future__ import annotations

import streamlit as st

from core.document_processor import DocumentProcessor
from core.vector_store import VectorStoreManager


def render_documents(
    processor: DocumentProcessor,
    vs_manager: VectorStoreManager,
) -> None:
    """Render the document library tab."""
    st.subheader("Indexed Documents")

    docs = processor.list_saved_documents()
    if not docs:
        st.info("No documents indexed yet. Upload files using the sidebar.")
        return

    # Summary metrics
    col1, col2 = st.columns(2)
    col1.metric("Documents", len(docs))
    col2.metric("Total chunks", vs_manager.chunk_count())

    st.markdown("---")

    # Per-document cards
    for doc in docs:
        with st.expander(f"**{doc.get('name', 'Unknown')}**", expanded=False):
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Chunks", doc.get("chunks", "?"))
            col_b.metric(
                "Size",
                _format_bytes(doc.get("size_bytes", 0)),
            )
            col_c.metric("ID", doc.get("id", "?")[:8] + "…")

            if st.button("Delete", key=f"del_{doc['id']}"):
                st.session_state[f"confirm_{doc['id']}"] = True

            if st.session_state.get(f"confirm_{doc['id']}"):
                st.warning(f"Are you sure you want to delete **{doc['name']}**?")
                col_yes, col_no = st.columns(2)
                if col_yes.button("Yes, delete", key=f"yes_{doc['id']}"):
                    removed = vs_manager.delete_document(doc["name"])
                    processor.delete_metadata(doc["id"])
                    st.session_state.pop(f"confirm_{doc['id']}", None)
                    st.rerun()
                if col_no.button("Cancel", key=f"no_{doc['id']}"):
                    st.session_state.pop(f"confirm_{doc['id']}", None)
                    st.rerun()


# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #

def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    elif n < 1024 ** 2:
        return f"{n / 1024:.1f} KB"
    return f"{n / 1024 ** 2:.1f} MB"

