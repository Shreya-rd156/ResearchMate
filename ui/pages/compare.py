"""Paper comparison tab. The structured comparison pipeline is connected in Phase 11."""

from __future__ import annotations

import streamlit as st

from ui.cards import render_empty_state


def render_compare_page() -> None:
    """Ask for two papers, or show the comparison placeholder."""
    paper_count = len(st.session_state.papers)

    if paper_count < 2:
        if paper_count == 1:
            body = (
                "You have one paper. Add another to compare objectives, methods, "
                "algorithms, results and limitations in one table."
            )
        else:
            body = (
                "Upload at least two papers to compare objectives, methods, "
                "algorithms, technologies, results and limitations in one table."
            )
        render_empty_state("Compare your papers", body, "compare")
        return

    render_empty_state(
        "Comparison is almost ready",
        "Your papers are ready. The comparison table will appear here once the "
        "comparison pipeline is connected.",
        "compare",
    )
