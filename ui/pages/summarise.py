"""Summarisation tab. The map-reduce pipeline is connected in Phase 10."""

from __future__ import annotations

import streamlit as st

from ui.cards import render_empty_state


def render_summarise_page() -> None:
    """Show the summarisation empty state, or a placeholder once papers exist."""
    if not st.session_state.papers:
        render_empty_state(
            "Summarise a paper",
            "Upload a research paper to generate a short or detailed summary, "
            "an abstract, methodology notes, key findings or a conclusion.",
            "summary",
        )
        return

    render_empty_state(
        "Summarisation is almost ready",
        "Your papers are in the library. The summary controls will appear here "
        "once the summarisation pipeline is connected.",
        "summary",
    )
