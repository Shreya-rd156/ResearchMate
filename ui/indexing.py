"""Index new papers, keep the session vector store in sync, and show errors.

Indexing happens before the sidebar is drawn so the library cards, Chunks stat
and Chat tab all see the new chunk counts in the same Streamlit run. Already
indexed papers are reused from `index_cache`, so adding a paper only embeds the
new one.
"""

from __future__ import annotations

import logging

import streamlit as st

from config import Settings
from core.exceptions import ResearchMateError
from core.indexer import (
    PaperVectors,
    build_vector_store,
    index_paper,
    paper_manifest_entry,
    save_vector_store,
)
from core.vector_store import clear_index_files

logger = logging.getLogger("researchmate")


def ensure_index(settings: Settings) -> None:
    """Index any papers that do not have cached vectors yet."""
    papers = st.session_state.get("papers", [])
    cache: dict[str, PaperVectors] = st.session_state.setdefault("index_cache", {})
    failed: set[str] = st.session_state.setdefault("index_failed_hashes", set())

    active_hashes = {
        str(paper.get("file_hash")).strip()
        for paper in papers
        if paper.get("file_hash")
    }
    removed = [file_hash for file_hash in list(cache) if file_hash not in active_hashes]
    for file_hash in removed:
        cache.pop(file_hash, None)
    if removed:
        st.session_state.index_dirty = True
    failed.intersection_update(active_hashes)

    if not papers:
        st.session_state.index_error = None
        failed.clear()

    for paper in papers:
        file_hash = str(paper.get("file_hash") or "").strip()
        bundle = cache.get(file_hash)
        if bundle is not None:
            paper["chunk_count"] = bundle.chunk_count

    pending = [
        paper
        for paper in papers
        if str(paper.get("file_hash") or "").strip()
        and str(paper.get("file_hash") or "").strip() not in cache
        and str(paper.get("file_hash") or "").strip() not in failed
        and paper.get("pages")
    ]

    if pending:
        _index_pending(pending, cache, failed, settings)

    if cache and (
        st.session_state.get("vector_store") is None
        or st.session_state.get("index_dirty")
    ):
        _rebuild_store(papers, cache, settings)
    elif not cache:
        if st.session_state.get("vector_store") is not None:
            st.session_state.vector_store = None
            try:
                clear_index_files(settings.index_dir)
            except OSError:
                logger.exception("Could not clear the saved search index")
            else:
                logger.info("Cleared the saved search index")
        st.session_state.index_dirty = False


def render_index_status() -> None:
    """Show an indexing problem and a button that retries the failed work."""
    error = st.session_state.get("index_error")
    if not error:
        return

    st.error(f"Search index: {error}")
    if st.button("Retry indexing", key="retry_index", type="primary"):
        st.session_state.index_failed_hashes.clear()
        st.session_state.index_error = None
        st.session_state.index_dirty = True
        st.rerun()


def _index_pending(
    pending: list[dict],
    cache: dict[str, PaperVectors],
    failed: set[str],
    settings: Settings,
) -> None:
    """Embed each new paper, collecting friendly failures."""
    failures: list[tuple[str, str]] = []
    indexed_count = 0
    chunk_total = 0
    noun = "paper" if len(pending) == 1 else "papers"

    with st.spinner(
        f"Building the search index for {len(pending)} {noun}. "
        "The first run downloads the embedding model once."
    ):
        for paper in pending:
            file_hash = str(paper.get("file_hash") or "").strip()
            display_name = str(
                paper.get("paper_name") or paper.get("title") or "Paper"
            )
            try:
                bundle = index_paper(
                    paper,
                    chunk_size=settings.chunk_size,
                    chunk_overlap=settings.chunk_overlap,
                    model_name=settings.embedding_model,
                )
            except ResearchMateError as exc:
                failed.add(file_hash)
                paper["chunk_count"] = 0
                failures.append((display_name, str(exc)))
                logger.warning("Indexing failed for %s: %s", display_name, exc)
                continue
            except Exception:
                failed.add(file_hash)
                paper["chunk_count"] = 0
                failures.append(
                    (
                        display_name,
                        "Unexpected indexing error. Check logs/app.log for details.",
                    )
                )
                logger.exception("Unexpected indexing failure for %s", display_name)
                continue

            cache[file_hash] = bundle
            paper["chunk_count"] = bundle.chunk_count
            st.session_state.index_dirty = True
            indexed_count += 1
            chunk_total += bundle.chunk_count
            logger.info(
                "Indexed %s: pages=%d chunks=%d model=%s",
                display_name,
                _as_int(paper.get("page_count")),
                bundle.chunk_count,
                settings.embedding_model,
            )

    if indexed_count:
        ready_noun = "paper" if indexed_count == 1 else "papers"
        st.toast(
            f"Search index ready: {chunk_total} chunks from {indexed_count} {ready_noun}.",
            icon="✅",
        )

    if failures:
        details = " ".join(f"{name}: {message}" for name, message in failures[:2])
        extra = "" if len(failures) <= 2 else f" (+{len(failures) - 2} more)"
        st.session_state.index_error = (
            f"Some papers could not be indexed. {details}{extra}"
        )


def _rebuild_store(
    papers: list[dict],
    cache: dict[str, PaperVectors],
    settings: Settings,
) -> None:
    """Merge cached vectors into the session store and save it to disk."""
    paper_meta = []
    for paper in papers:
        file_hash = str(paper.get("file_hash") or "").strip()
        bundle = cache.get(file_hash)
        if bundle is not None:
            paper_meta.append(paper_manifest_entry(paper, bundle.chunk_count))

    try:
        store = build_vector_store(cache, paper_meta=paper_meta)
    except ResearchMateError as exc:
        st.session_state.index_error = str(exc)
        st.session_state.index_dirty = False
        logger.exception("Could not build the vector store")
        return

    st.session_state.vector_store = store
    try:
        save_vector_store(store, settings.index_dir)
    except ResearchMateError as exc:
        st.session_state.index_error = str(exc)
        logger.exception("Could not save the vector store")
    else:
        logger.info(
            "Saved search index: papers=%d chunks=%d model=%s",
            len(store.paper_hashes),
            len(store),
            store.model_name,
        )
    st.session_state.index_dirty = False


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
