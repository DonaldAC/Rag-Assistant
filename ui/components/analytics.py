"""Analytics tab — charts for token usage, retrieval scores, document coverage."""

from __future__ import annotations

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def render_analytics() -> None:
    """Render the analytics tab using data stored in session state."""
    st.subheader("Session Analytics")

    turn_stats: list[dict] = st.session_state.get("turn_stats", [])

    if not turn_stats:
        st.info("No conversation data yet. Start chatting to see analytics.")
        return

    df = pd.DataFrame(turn_stats)

    # ---- Summary metrics --------------------------------------------- #
    col1, col2, col3 = st.columns(3)
    col1.metric("Total questions", len(df))
    col2.metric("Avg answer length (words)", int(df["answer_len"].mean()))
    col3.metric("Avg sources per turn", f"{df['source_count'].mean():.1f}")

    st.markdown("---")

    # ---- Answer length over turns ------------------------------------ #
    st.markdown("**Answer length per turn (words)**")
    df_plot = df.reset_index().rename(columns={"index": "Turn"})
    fig_len = px.bar(
        df_plot,
        x="Turn",
        y="answer_len",
        labels={"Turn": "Turn", "answer_len": "Words"},
        color_discrete_sequence=["#4f8bf9"],
    )
    fig_len.update_layout(showlegend=False, height=300)
    st.plotly_chart(fig_len, use_container_width=True)

    # ---- Sources retrieved per turn ---------------------------------- #
    st.markdown("**Chunks retrieved per turn**")
    fig_src = px.line(
        df.reset_index(),
        x="index",
        y="source_count",
        markers=True,
        labels={"index": "Turn", "source_count": "Chunks"},
        color_discrete_sequence=["#f97b4f"],
    )
    fig_src.update_layout(height=250)
    st.plotly_chart(fig_src, use_container_width=True)

    # ---- Document coverage pie --------------------------------------- #
    st.markdown("**Document coverage (by turn)**")
    all_sources: list[str] = []
    for row in turn_stats:
        all_sources.extend(row.get("sources", []))

    if all_sources:
        source_counts = pd.Series(all_sources).value_counts().reset_index()
        source_counts.columns = ["source", "count"]
        fig_pie = px.pie(
            source_counts,
            names="source",
            values="count",
            hole=0.4,
        )
        fig_pie.update_layout(height=350)
        st.plotly_chart(fig_pie, use_container_width=True)

    # ---- Raw data table ---------------------------------------------- #
    with st.expander("Raw turn data", expanded=False):
        st.dataframe(df, use_container_width=True)

    # ---- Reset button ------------------------------------------------ #
    if st.button("Reset analytics"):
        st.session_state["turn_stats"] = []
        st.rerun()
