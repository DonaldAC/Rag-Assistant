"""Chat interface component."""

from __future__ import annotations

import streamlit as st

from core.chains import ChainBuilder
from core.memory_manager import MemoryManager


def render_chat(builder: ChainBuilder, memory: MemoryManager, chain_type: str) -> None:
    """Render the full chat tab (history + input box)."""

    # ---- Initialize message history ----------------------------------- #
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # ---- Render message history --------------------------------------- #
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("source_documents"):
                _render_sources(msg["source_documents"])

    # ---- Chat input --------------------------------------------------- #
    user_input = st.chat_input("Ask a question about your documents…")
    if not user_input:
        return

    # Append user message to history
    st.session_state["messages"].append({"role": "user", "content": user_input})

    # Echo user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                if chain_type == "sequential":
                    result = builder.ask_sequential(user_input)
                else:
                    result = builder.ask(user_input)

                answer = result.get("answer", "No answer returned.")
                sources = result.get("source_documents", [])

                st.markdown(answer)
                _render_sources(sources)

                # Store token/source info for analytics
                _update_session_stats(user_input, answer, sources)

                # Append assistant message to history
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": answer,
                    "source_documents": sources,
                })

                st.rerun()  # refocus cursor on chat input

            except RuntimeError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")


# ------------------------------------------------------------------ #
# Helpers                                                             #
# ------------------------------------------------------------------ #

def _render_sources(sources: list) -> None:
    if not sources:
        return
    unique_sources = {doc.metadata.get("source", "unknown") for doc in sources}
    with st.expander(f"Sources ({len(sources)} chunks)", expanded=False):
        for doc in sources:
            src = doc.metadata.get("source", "unknown")
            chunk = doc.metadata.get("chunk_index", "?")
            st.caption(f"**{src}** — chunk {chunk}")
            st.text(doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""))


def _update_session_stats(question: str, answer: str, sources: list) -> None:
    """Append a turn record to session state for the analytics tab."""
    if "turn_stats" not in st.session_state:
        st.session_state["turn_stats"] = []
    st.session_state["turn_stats"].append(
        {
            "question": question,
            "answer_len": len(answer.split()),
            "source_count": len(sources),
            "sources": list({d.metadata.get("source", "?") for d in sources}),
        }
    )
