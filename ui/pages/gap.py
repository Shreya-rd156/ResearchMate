"""Research gap tab. The two-section analysis is connected in Phase 12."""

from __future__ import annotations

import streamlit as st

from ui.cards import render_empty_state


def render_gap_page() -> None:
    """Show the gap-analysis empty state, or a placeholder once papers exist."""
    if not st.session_state.papers:
        render_empty_state(
            "Research gap analysis",
            "Upload papers to separate limitations explicitly stated by the "
            "authors from AI-suggested gaps and future directions.",
            "gap",
        )
        return

    render_empty_state(
        "Gap analysis is almost ready",
        "Your papers are in the library. The two-section analysis will appear "
        "here once the gap-analysis pipeline is connected.",
        "gap",
    )
