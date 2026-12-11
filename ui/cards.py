"""Reusable visual building blocks: brand mark, hero, stats, cards, empty states."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Callable

import streamlit as st

from ui.uploads import render_pdf_uploader

# Small line icons drawn as inline SVG so they inherit the current text colour
# and do not need an icon font or an extra dependency.
_ICONS = {
    "spark": (
        '<path d="M12 3v3M12 18v3M3 12h3M18 12h3'
        'M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1'
        'M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1"/>'
    ),
    "chat": (
        '<path d="M21 12a8 8 0 0 1-8 8H7l-4 3v-5.5A8 8 0 1 1 21 12Z"/>'
        '<path d="M8 10h8M8 14h5"/>'
    ),
    "summary": (
        '<rect x="5" y="3" width="14" height="18" rx="2"/>'
        '<path d="M9 8h6M9 12h6M9 16h4"/>'
    ),
    "compare": (
        '<rect x="3" y="4" width="7" height="16" rx="1.5"/>'
        '<rect x="14" y="4" width="7" height="16" rx="1.5"/>'
        '<path d="M6.5 8h0M17.5 8h0M6.5 12h0M17.5 12h0"/>'
    ),
    "upload": (
        '<path d="M12 16V4"/><path d="m7 9 5-5 5 5"/>'
        '<path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>'
    ),
    "library": (
        '<path d="M4 4h4v16H4zM10 4h4v16h-4z"/>'
        '<path d="M16.5 4.8 20 4l2 15-3.5.8z"/>'
    ),
    "gap": (
        '<circle cx="10.5" cy="10.5" r="6.5"/>'
        '<path d="m19.5 19.5-4.2-4.2"/><path d="M8 10.5h5M10.5 8v5"/>'
    ),
}


def _icon(name: str, css_class: str = "rm-icon") -> str:
    """Return an inline SVG icon as HTML."""
    body = _ICONS.get(name, _ICONS["spark"])
    return (
        f'<svg class="{css_class}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true" focusable="false">{body}</svg>'
    )


def _as_int(value: object) -> int:
    """Turn a count into an int without crashing on missing metadata."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


def render_brand() -> None:
    """Sidebar logo and product name."""
    st.markdown(
        f"""
        <div class="rm-brand">
          <div class="rm-brand-mark">{_icon("spark")}</div>
          <div>
            <div class="rm-brand-name">ResearchMate</div>
            <div class="rm-brand-tag">AI research assistant</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _feature_card(icon_name: str, title: str, body: str) -> str:
    """Build one feature card for the hero grid."""
    return (
        '<div class="rm-feature-card">'
        f'<div class="rm-feature-icon">{_icon(icon_name)}</div>'
        f'<div class="rm-feature-title">{html.escape(title)}</div>'
        f'<div class="rm-feature-body">{html.escape(body)}</div>'
        "</div>"
    )


def render_hero(*, upload_key: str, max_upload_mb: int) -> None:
    """Show the empty-library landing section and its drag-and-drop uploader."""
    features = "".join(
        [
            _feature_card(
                "chat",
                "Ask",
                "Get answers grounded in your own papers, with paper and page citations.",
            ),
            _feature_card(
                "summary",
                "Summarise",
                "Turn long papers into abstracts, methodology notes and key findings.",
            ),
            _feature_card(
                "compare",
                "Compare",
                "See objectives, methods and results side by side across papers.",
            ),
        ]
    )

    st.markdown(
        f"""
        <section class="rm-hero">
          <div class="rm-eyebrow">Research, read faster</div>
          <h1>Welcome to ResearchMate – Your AI Research Assistant.</h1>
          <p class="rm-hero-sub">
            Upload research papers, ask questions in plain language, and get
            answers grounded in the exact pages you provide.
          </p>
          <div class="rm-feature-grid">{features}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="rm-upload-head">Start with your papers</div>'
        f'<div class="rm-upload-sub">Drag and drop text-based PDFs below. '
        f"Up to {max_upload_mb} MB each.</div>",
        unsafe_allow_html=True,
    )
    render_pdf_uploader(
        upload_key,
        label="Upload research papers",
        max_upload_mb=max_upload_mb,
    )


def render_stats_strip(papers: list[dict], model_name: str) -> None:
    """Show library totals and the active model when papers are loaded."""
    page_count = sum(_as_int(paper.get("page_count")) for paper in papers)
    chunk_count = sum(_as_int(paper.get("chunk_count")) for paper in papers)
    model = html.escape(model_name or "Not configured")

    st.markdown(
        f"""
        <div class="rm-stats">
          <div class="rm-stat">
            <div class="rm-stat-value">{len(papers)}</div>
            <div class="rm-stat-label">Papers</div>
          </div>
          <div class="rm-stat">
            <div class="rm-stat-value">{page_count}</div>
            <div class="rm-stat-label">Pages</div>
          </div>
          <div class="rm-stat">
            <div class="rm-stat-value">{chunk_count}</div>
            <div class="rm-stat-label">Chunks</div>
          </div>
          <div class="rm-stat">
            <div class="rm-stat-value rm-model" title="{model}">{model}</div>
            <div class="rm-stat-label">Current model</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, body: str, icon_name: str = "spark") -> None:
    """A friendly card shown instead of a blank screen."""
    st.markdown(
        f"""
        <div class="rm-empty">
          <div class="rm-empty-icon">{_icon(icon_name)}</div>
          <div class="rm-empty-title">{html.escape(title)}</div>
          <div class="rm-empty-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_paper_card(
    paper: dict,
    index: int,
    on_remove: Callable[[dict], None] | None = None,
) -> bool:
    """Show one paper in the sidebar library.

    Returns True when the user clicked Remove. Removing a paper also drops its
    cached vectors and rebuilds the saved search index.
    """
    paper_name = str(paper.get("paper_name") or "Untitled paper")
    title = str(paper.get("title") or Path(paper_name).stem)
    safe_title = html.escape(title)

    pages = paper.get("page_count")
    words = paper.get("word_count")
    chunks = paper.get("chunk_count")
    details: list[str] = []
    if pages is not None:
        details.append(f"{_as_int(pages)} pages")
    if words is not None:
        details.append(f"{_as_int(words):,} words")
    if chunks is not None:
        details.append(f"{_as_int(chunks)} chunks")
    meta = html.escape(" · ".join(details) or "Index details unavailable")

    suffix = str(paper.get("file_hash") or index)[:16]
    clicked = False

    with st.container(key=f"paper_card_{suffix}"):
        text_col, action_col = st.columns([5, 1], vertical_alignment="center")
        with text_col:
            st.markdown(
                f'<div class="rm-paper-title">{safe_title}</div>'
                f'<div class="rm-paper-meta">{meta}</div>',
                unsafe_allow_html=True,
            )
        with action_col:
            clicked = st.button(
                "Remove",
                key=f"remove_paper_{suffix}",
                type="tertiary",
                help="Remove this paper from the library",
                disabled=on_remove is None,
            )

    return clicked
