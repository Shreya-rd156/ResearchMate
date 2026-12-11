"""ResearchMate – AI Research Assistant.

Run with:
    streamlit run app.py

This file is the entry point only. It loads settings, prepares the design
system, indexes new papers, draws the sidebar, then hands each tab to a small
UI module. Retrieval and LLM generation are connected in later phases.
"""

from __future__ import annotations

import streamlit as st

from config import get_settings
from ui.cards import render_hero, render_stats_strip
from ui.chat import render_chat_page
from ui.indexing import ensure_index, render_index_status
from ui.pages.compare import render_compare_page
from ui.pages.gap import render_gap_page
from ui.pages.summarise import render_summarise_page
from ui.sidebar import render_sidebar
from ui.state import active_model_name, init_session_state
from ui.theme import FAVICON_PATH, load_styles
from ui.uploads import render_upload_notices
from utils.logger import setup_logging

st.set_page_config(
    page_title="ResearchMate | AI Research Assistant",
    page_icon=str(FAVICON_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    settings = get_settings()
except ValueError as exc:
    st.error(f"Configuration problem: {exc}")
    st.caption("Open .env, correct the value, then reload the app.")
    st.stop()

init_session_state(settings)
logger = setup_logging()
if not st.session_state.app_started:
    logger.info(
        "ResearchMate UI started (provider=%s, model=%s)",
        settings.llm_provider,
        settings.active_model,
    )
    st.session_state.app_started = True


def _remove_paper(paper: dict) -> None:
    """Drop one paper and its cached vectors from this session's library."""
    target = paper.get("file_hash")
    if not target:
        return
    before = len(st.session_state.papers)
    st.session_state.papers = [
        item
        for item in st.session_state.papers
        if item.get("file_hash") != target
    ]

    cache = st.session_state.get("index_cache", {})
    if target in cache:
        cache.pop(target, None)
        st.session_state.index_dirty = True

    failed = st.session_state.get("index_failed_hashes")
    if failed is not None:
        failed.discard(target)
        if not failed:
            st.session_state.index_error = None

    logger.info(
        "Removed paper %s (%d -> %d papers)",
        paper.get("paper_name") or paper.get("title") or target,
        before,
        len(st.session_state.papers),
    )


load_styles()
ensure_index(settings)
render_sidebar(settings, on_remove_paper=_remove_paper)
render_upload_notices()
render_index_status()

papers = st.session_state.papers

if papers:
    render_stats_strip(papers, active_model_name())
else:
    render_hero(
        upload_key="hero_pdf_upload",
        max_upload_mb=settings.max_upload_mb,
    )

chat_tab, summarise_tab, compare_tab, gap_tab = st.tabs(
    [
        "Chat",
        "Summarisation",
        "Paper Comparison",
        "Research Gap Analysis",
    ]
)

with chat_tab:
    render_chat_page()

with summarise_tab:
    render_summarise_page()

with compare_tab:
    render_compare_page()

with gap_tab:
    render_gap_page()
