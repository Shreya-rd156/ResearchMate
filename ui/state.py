"""Session state shared by the ResearchMate UI.

Streamlit reruns app.py from top to bottom on every click. Values stored in
`st.session_state` survive those reruns, which is how the app remembers the
current papers, chat messages and settings.

The paper library and chat messages are still session state. The FAISS index
is the first artifact written to disk; a persistent library and chat database
arrive in later phases.
"""

from __future__ import annotations

import streamlit as st

from config import Settings


def init_session_state(settings: Settings) -> None:
    """Create every state key once, using config.py values as the defaults.

    `setdefault` is important: it must not overwrite a value the user already
    changed in the Settings panel during this session.
    """
    defaults = {
        "app_started": False,
        "papers": [],
        "processed_uploads": {},
        "upload_notices": [],
        "index_cache": {},
        "vector_store": None,
        "index_failed_hashes": set(),
        "index_error": None,
        "index_dirty": False,
        "messages": [],
        "chats": [],
        "active_chat_id": None,
        "pending_question": None,
        "ui_provider": settings.llm_provider,
        "ui_gemini_model": settings.gemini_model,
        "ui_ollama_model": settings.ollama_model,
        "ui_top_k": settings.top_k,
        "ui_temperature": settings.temperature,
        "ui_similarity_threshold": settings.similarity_threshold,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def active_model_name() -> str:
    """Return the model name that matches the provider chosen in Settings."""
    if st.session_state.ui_provider == "ollama":
        return st.session_state.ui_ollama_model
    return st.session_state.ui_gemini_model


def start_new_chat() -> None:
    """Reset the visible conversation without touching the paper library."""
    st.session_state.messages = []
    st.session_state.active_chat_id = None
    st.session_state.pending_question = None


def clear_current_chat() -> None:
    """Remove messages from the current chat."""
    st.session_state.messages = []
    st.session_state.pending_question = None
