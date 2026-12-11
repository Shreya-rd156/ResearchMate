"""Load the shared design system and expose the UI asset paths.

Keeping this in one place means app.py, the sidebar and the chat page all use
the same stylesheet and the same avatar images.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

_UI_DIR = Path(__file__).resolve().parent
_STYLES_PATH = _UI_DIR / "styles.css"

ASSETS_DIR = _UI_DIR / "assets"
FAVICON_PATH = ASSETS_DIR / "favicon.png"
AVATAR_USER_PATH = ASSETS_DIR / "avatar_user.png"
AVATAR_ASSISTANT_PATH = ASSETS_DIR / "avatar_assistant.png"


def load_styles() -> None:
    """Inject ui/styles.css into the Streamlit page.

    Streamlit reads unsafe HTML from the browser, so the CSS is applied on
    every rerun. The file is small and this keeps live edits visible without
    clearing a cache.
    """
    css = _STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
