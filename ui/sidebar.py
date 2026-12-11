"""The persistent sidebar: brand, chat actions, uploads, library, history, settings."""

from __future__ import annotations

from typing import Callable

import streamlit as st

from config import Settings
from ui.cards import render_brand, render_paper_card
from ui.state import clear_current_chat, start_new_chat
from ui.uploads import render_pdf_uploader


def render_sidebar(
    settings: Settings,
    on_remove_paper: Callable[[dict], None] | None = None,
) -> None:
    """Draw the whole sidebar.

    Args:
        settings: Loaded app settings, used for limits and widget defaults.
        on_remove_paper: Callback that removes the paper and its cached vectors.
    """
    with st.sidebar:
        render_brand()

        if st.button(
            "＋ New Chat",
            key="new_chat",
            type="primary",
            use_container_width=True,
        ):
            start_new_chat()
            st.rerun()

        clear_disabled = not st.session_state.messages
        if st.button(
            "Clear Chat",
            key="clear_chat",
            use_container_width=True,
            disabled=clear_disabled,
            help="Remove the messages in the current chat.",
        ):
            clear_current_chat()
            st.rerun()

        st.markdown('<div class="rm-side-label">Papers</div>', unsafe_allow_html=True)
        render_pdf_uploader(
            "sidebar_pdf_upload",
            label="Upload research papers",
            max_upload_mb=settings.max_upload_mb,
        )
        _render_library(on_remove_paper)

        st.markdown(
            '<div class="rm-side-label">Chat history</div>',
            unsafe_allow_html=True,
        )
        _render_chat_history()

        with st.expander("Settings"):
            _render_settings(settings)


def _render_library(on_remove_paper: Callable[[dict], None] | None) -> None:
    """Show one card per indexed paper, or a short empty hint."""
    papers = st.session_state.papers
    if not papers:
        st.markdown(
            '<div class="rm-mini-empty">No papers yet. Upload a PDF above to begin.</div>',
            unsafe_allow_html=True,
        )
        return

    for index, paper in enumerate(papers):
        clicked = render_paper_card(paper, index, on_remove=on_remove_paper)
        if clicked and on_remove_paper is not None:
            on_remove_paper(paper)
            st.rerun()


def _render_chat_history() -> None:
    """List saved conversations. Loading their messages is added with SQLite."""
    chats = st.session_state.chats
    if not chats:
        st.markdown(
            '<div class="rm-mini-empty">No conversations yet.</div>',
            unsafe_allow_html=True,
        )
        return

    for chat in chats:
        chat_id = chat.get("id")
        title = str(chat.get("title") or "Untitled chat")
        if st.button(
            title,
            key=f"open_chat_{chat_id}",
            use_container_width=True,
        ):
            st.session_state.active_chat_id = chat_id
            st.rerun()


def _render_settings(settings: Settings) -> None:
    """Runtime controls. Values stay in session state for now."""
    provider = st.selectbox(
        "Provider",
        options=["gemini", "ollama"],
        key="ui_provider",
        format_func=lambda value: (
            "Google Gemini" if value == "gemini" else "Ollama (local)"
        ),
        help="The provider used for generation. Switch it in .env or here.",
    )

    if provider == "gemini":
        st.text_input(
            "Gemini model",
            key="ui_gemini_model",
            help="Model id from your Gemini account. The default comes from .env.",
        )
    else:
        st.text_input(
            "Ollama model",
            key="ui_ollama_model",
            help="Model name available in your local Ollama installation.",
        )

    st.slider(
        "Top-k chunks",
        min_value=1,
        max_value=10,
        key="ui_top_k",
        help="How many passages retrieval starts with before MMR re-ranking.",
    )
    st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        step=0.05,
        key="ui_temperature",
        help="Lower values give more focused answers.",
    )
    st.slider(
        "Similarity threshold",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        key="ui_similarity_threshold",
        help="If the best match is below this score, the app refuses instead of guessing.",
    )
    st.caption(
        f"Embeddings: {settings.embedding_model} · "
        f"{settings.chunk_size}-character chunks, {settings.chunk_overlap} overlap."
    )
    st.caption("These controls apply to this browser session.")
