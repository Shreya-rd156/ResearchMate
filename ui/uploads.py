"""PDF upload widget plus the flow that turns new uploads into library papers.

The widget is shown twice (sidebar and empty-library hero). Both instances use
the same processing code, so a file behaves identically wherever it is
dropped. Each upload is processed once: Streamlit keeps uploaded files across
reruns, and `processed_uploads` remembers which files were already handled.
"""

from __future__ import annotations

import logging
from typing import Protocol

import streamlit as st

from core.exceptions import PDFError
from core.pdf_loader import ExtractedPaper, extract_pdf

logger = logging.getLogger("researchmate")


class UploadLike(Protocol):
    """The small part of Streamlit's UploadedFile this module needs."""

    name: str
    file_id: str
    size: int

    def getvalue(self) -> bytes: ...


def render_pdf_uploader(
    key: str,
    *,
    label: str,
    max_upload_mb: int,
) -> list:
    """Render a multi-file PDF picker and process any new files.

    Args:
        key: Unique Streamlit key, because the app shows two uploaders.
        label: Accessible label for the uploader.
        max_upload_mb: Size limit for each PDF, in megabytes.

    Returns:
        A list of Streamlit UploadedFile objects (empty when nothing is chosen).
    """
    files = st.file_uploader(
        label,
        type=["pdf"],
        accept_multiple_files=True,
        key=key,
        help=f"Text-based PDFs only, up to {max_upload_mb} MB each.",
        max_upload_size=max_upload_mb,
        label_visibility="collapsed",
    )

    if files is None:
        return []
    if not isinstance(files, list):
        files = [files]

    if files:
        _handle_new_uploads(files, max_upload_mb)
        noun = "PDF" if len(files) == 1 else "PDFs"
        st.caption(f"{len(files)} {noun} selected.")
    return files


def ingest_files(
    files: list[UploadLike],
    *,
    papers: list[dict],
    processed: dict[str, str],
    max_upload_mb: int,
) -> list[tuple[str, str]]:
    """Validate and extract every file that has not been seen before.

    Mutates `papers` (new paper dictionaries) and `processed` (file id to
    outcome). Returns a list of `(level, message)` notices for the UI:
    level is "success", "info" or "error".

    This function does not use Streamlit, so it can be tested directly.
    """
    notices: list[tuple[str, str]] = []
    existing_hashes = {
        str(paper.get("file_hash"))
        for paper in papers
        if paper.get("file_hash")
    }

    for uploaded in files:
        upload_id = _upload_id(uploaded)
        if upload_id in processed:
            continue

        processed[upload_id] = "processing"
        display_name = _display_name(uploaded.name)

        try:
            paper = extract_pdf(
                uploaded.getvalue(),
                file_name=display_name,
                max_upload_mb=max_upload_mb,
            )
        except PDFError as exc:
            processed[upload_id] = "error"
            notices.append(("error", str(exc)))
            logger.warning("Upload rejected (%s): %s", display_name, exc)
            continue
        except Exception:
            processed[upload_id] = "error"
            notices.append(
                (
                    "error",
                    f"{display_name} could not be read. The file may be damaged; "
                    "try another PDF.",
                )
            )
            logger.exception("Unexpected PDF failure for %s", display_name)
            continue

        if paper.file_hash in existing_hashes:
            processed[upload_id] = paper.file_hash
            notices.append(("info", f"{display_name} is already in your library."))
            continue

        papers.append(_to_paper_state(paper))
        existing_hashes.add(paper.file_hash)
        processed[upload_id] = paper.file_hash
        notices.append(
            (
                "success",
                f'Added "{paper.title}" ({paper.page_count} pages, '
                f"{paper.word_count:,} words).",
            )
        )
        logger.info(
            "Extracted %s: pages=%d words=%d hash=%s",
            paper.file_name,
            paper.page_count,
            paper.word_count,
            paper.file_hash[:12],
        )

    return notices


def render_upload_notices() -> None:
    """Show one-run upload results at the top of the main area, then clear them."""
    notices = st.session_state.get("upload_notices", [])
    st.session_state.upload_notices = []
    for level, message in notices:
        if level == "success":
            st.success(message)
        elif level == "error":
            st.error(message)
        else:
            st.info(message)


def _handle_new_uploads(files: list[UploadLike], max_upload_mb: int) -> None:
    """Process uploads and rerun so the library and stats reflect the change."""
    notices = ingest_files(
        files,
        papers=st.session_state.papers,
        processed=st.session_state.processed_uploads,
        max_upload_mb=max_upload_mb,
    )
    if notices:
        st.session_state.setdefault("upload_notices", []).extend(notices)
        st.rerun()


def _to_paper_state(paper: ExtractedPaper) -> dict:
    """Convert an extracted paper into the dictionary stored in session state."""
    return {
        "file_hash": paper.file_hash,
        "file_name": paper.file_name,
        "paper_name": paper.file_name,
        "title": paper.title,
        "page_count": paper.page_count,
        "word_count": paper.word_count,
        "char_count": paper.char_count,
        "pages_with_text": paper.pages_with_text,
        "file_size": paper.file_size,
        "pages": [
            {"page_number": page.page_number, "text": page.text}
            for page in paper.pages
        ],
        "full_text": paper.full_text,
    }


def _upload_id(uploaded: UploadLike) -> str:
    """Stable id for one uploaded file, used to process it only once."""
    file_id = getattr(uploaded, "file_id", None)
    if file_id:
        return str(file_id)
    return f"{uploaded.name}:{getattr(uploaded, 'size', 0)}"


def _display_name(file_name: str) -> str:
    """Strip folder prefixes and control characters from a display name."""
    name = str(file_name).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(character for character in name if character.isprintable()).strip()
    return name or "document.pdf"
