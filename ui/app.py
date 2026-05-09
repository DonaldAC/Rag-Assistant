"""Streamlit entry point — run with: streamlit run ui/app.py"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when running from ui/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from config import settings
from core.document_processor import DocumentProcessor
from core.vector_store import VectorStoreManager
from core.memory_manager import MemoryManager
from core.chains import ChainBuilder
from ui.components.sidebar import render_sidebar
from ui.components.chat import render_chat
from ui.components.documents import render_documents
from ui.components.analytics import render_analytics


# ------------------------------------------------------------------ #
# Page config                                                          #
# ------------------------------------------------------------------ #
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ #
# Session-state singletons                                             #
# ------------------------------------------------------------------ #
@st.cache_resource
def get_processor() -> DocumentProcessor:
    return DocumentProcessor()


@st.cache_resource
def get_vs_manager() -> VectorStoreManager:
    mgr = VectorStoreManager()
    if mgr.index_exists():
        try:
            mgr.load()
        except Exception as e:
            st.warning(f"Could not load existing index: {e}. Starting fresh.")
    return mgr


def get_memory(memory_type: str) -> MemoryManager:
    """Return or recreate memory if type changed."""
    if "memory" not in st.session_state:
        st.session_state["memory"] = MemoryManager(memory_type)
    # elif st.session_state["memory"]._memory_type != memory_type:
    elif st.session_state["memory"].memory_type != memory_type:
        st.session_state["memory"].switch_type(memory_type)
    return st.session_state["memory"]


def get_builder(vs_manager: VectorStoreManager, memory: MemoryManager) -> ChainBuilder:
    if "builder" not in st.session_state:
        st.session_state["builder"] = ChainBuilder(vs_manager, memory)
    else:
        # Keep memory reference in sync
        # st.session_state["builder"]._memory = memory
        st.session_state["builder"].update_memory(memory)
    return st.session_state["builder"]


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #
def main() -> None:
    processor = get_processor()
    vs_manager = get_vs_manager()

    # Sidebar (returns user-selected settings)
    ui_settings = render_sidebar(processor, vs_manager)

    # Memory (may switch type)
    memory = get_memory(ui_settings["memory_type"])

    # Handle "clear conversation" button
    if st.session_state.pop("clear_memory", False):
        memory.clear()
        st.session_state.pop("builder", None)
        st.rerun()

    # Chain builder
    builder = get_builder(vs_manager, memory)
    # builder.invalidate_cache()  # rebuild if settings changed

    if st.session_state.pop("invalidate_chain", False):
        builder = get_builder(vs_manager, memory)

    # Main tabs
    tab_chat, tab_docs, tab_analytics = st.tabs(["Chat", "Documents", "Analytics"])

    with tab_chat:
        render_chat(builder, memory, chain_type=ui_settings["chain_type"])

    with tab_docs:
        render_documents(processor, vs_manager)

    with tab_analytics:
        render_analytics()


if __name__ == "__main__":
    main()
