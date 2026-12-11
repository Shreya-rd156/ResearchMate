"""Chat tab: empty state, message bubbles, citations, sources, download."""

from __future__ import annotations

import html

import streamlit as st

from ui.cards import render_empty_state
from ui.theme import AVATAR_ASSISTANT_PATH, AVATAR_USER_PATH

SUGGESTED_QUESTIONS = (
    "Explain this paper in simple language",
    "What is the main objective?",
    "What problem does it address?",
    "Which algorithms and technologies are used?",
    "Explain the methodology",
    "What are the major findings?",
    "What are the limitations?",
    "What future improvements are possible?",
)


def _as_markdown(messages: list[dict]) -> str:
    """Turn the visible conversation into a portable Markdown file."""
    lines = ["# ResearchMate chat", ""]
    for message in messages:
        speaker = "You" if message.get("role") == "user" else "ResearchMate"
        lines.extend(
            [
                f"**{speaker}**",
                "",
                str(message.get("content", "")).strip(),
                "",
            ]
        )
        citations = message.get("citations") or []
        if citations:
            labels = [
                f"{item.get('paper_name', '')}, p.{item.get('page_number', '')}"
                for item in citations
            ]
            lines.extend([f"Citations: {'; '.join(labels)}", ""])
        lines.extend(["---", ""])
    return "\n".join(lines).strip() + "\n"


def _render_citation_chips(citations: list[dict]) -> None:
    """Small pills under an answer, built from retrieved metadata."""
    chips = []
    for citation in citations:
        paper = html.escape(str(citation.get("paper_name", "Paper")))
        page = html.escape(str(citation.get("page_number", "?")))
        chips.append(f'<span class="rm-chip">{paper} · p.{page}</span>')
    if chips:
        st.markdown(
            f'<div class="rm-chips">{"".join(chips)}</div>',
            unsafe_allow_html=True,
        )


def _render_sources(sources: list[dict]) -> None:
    """Expandable panel with the snippets that backed an answer."""
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            paper = html.escape(str(source.get("paper_name", "Paper")))
            page = html.escape(str(source.get("page_number", "?")))
            section = str(source.get("section") or "").strip()
            snippet = html.escape(
                str(source.get("snippet") or source.get("text") or "")
            )
            head = f"{paper} · p.{page}"
            if section:
                head = f"{head} · {html.escape(section)}"
            st.markdown(
                f'<div class="rm-source">'
                f'<div class="rm-source-head">{head}</div>'
                f'<div class="rm-source-body">{snippet}</div>'
                "</div>",
                unsafe_allow_html=True,
            )


def _has_index(papers: list[dict]) -> bool:
    """True when at least one paper has stored chunks ready for retrieval."""
    for paper in papers:
        try:
            if int(paper.get("chunk_count") or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def render_chat_page() -> None:
    """Draw the Chat tab. The RAG backend is connected in later phases."""
    papers = st.session_state.papers
    messages = st.session_state.messages

    if not papers:
        render_empty_state(
            "Upload a paper to get started",
            "ResearchMate answers only from the papers in your library, with "
            "paper and page citations.",
            "chat",
        )
        st.chat_input(
            "Upload a paper to start chatting",
            key="chat_input",
            disabled=True,
        )
        st.caption("The chat box unlocks when your library has at least one paper.")
        return

    if not _has_index(papers):
        render_empty_state(
            "Search index not ready",
            "Your papers are extracted, but the local search index is not ready yet. "
            "Use Retry indexing above, or upload another paper.",
            "library",
        )
        st.chat_input(
            "Chat unlocks when the index is ready",
            key="chat_input",
            disabled=True,
        )
        st.caption("The chat box unlocks after at least one paper is indexed.")
        return

    header_col, download_col = st.columns([4, 1], vertical_alignment="center")
    with header_col:
        st.markdown(
            '<div class="rm-chat-heading">Chat with your papers</div>'
            '<div class="rm-chat-sub">Answers come only from retrieved pages, '
            "with citations.</div>",
            unsafe_allow_html=True,
        )
    with download_col:
        st.download_button(
            "Download chat",
            data=_as_markdown(messages) if messages else "",
            file_name="researchmate-chat.md",
            mime="text/markdown",
            disabled=not messages,
            use_container_width=True,
        )

    if not messages:
        st.markdown(
            '<div class="rm-suggest-label">Try a question</div>',
            unsafe_allow_html=True,
        )
        columns = st.columns(2)
        for index, question in enumerate(SUGGESTED_QUESTIONS):
            with columns[index % 2]:
                if st.button(
                    question,
                    key=f"suggested_question_{index}",
                    use_container_width=True,
                ):
                    st.session_state.pending_question = question
                    st.rerun()

    for message in messages:
        role = "user" if message.get("role") == "user" else "assistant"
        avatar = (
            str(AVATAR_USER_PATH) if role == "user" else str(AVATAR_ASSISTANT_PATH)
        )
        with st.chat_message(role, avatar=avatar):
            st.markdown(str(message.get("content", "")))
            citations = message.get("citations") or []
            if citations:
                _render_citation_chips(citations)
            sources = message.get("sources") or []
            if sources:
                _render_sources(sources)

    question = st.chat_input("Ask a question about your papers", key="chat_input")
    if question:
        # The retrieval and generation pipeline consumes this in a later phase.
        st.session_state.pending_question = question
        st.rerun()
