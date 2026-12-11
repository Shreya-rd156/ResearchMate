"""Validate a PDF, extract its text page by page, and clean that text.

PyMuPDF opens the PDF and gives us the text layer that a PDF viewer can
select. A scanned PDF has only pictures and no text layer, so it is rejected
with a clear message instead of producing an empty index.

Nothing here touches Streamlit or the filesystem: bytes in, a structured
paper object out. That makes the whole module easy to test.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from core.exceptions import (
    CorruptPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFExtractionError,
    PDFTooLargeError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)

# A useful paper needs a minimum amount of selectable text. These values are
# deliberately low so short papers still pass while image-only PDFs do not.
MIN_TEXT_CHARS = 50
MIN_PAGE_CHARS = 20
MIN_TEXT_PAGE_RATIO = 0.2
MAX_TITLE_CHARS = 180


@dataclass(frozen=True)
class PageText:
    """The cleaned text of one PDF page, numbered from 1."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ExtractedPaper:
    """Everything later phases need to know about one uploaded paper."""

    file_name: str
    file_hash: str
    file_size: int
    title: str
    page_count: int
    pages: tuple[PageText, ...]
    full_text: str
    word_count: int
    char_count: int
    pages_with_text: int


# Characters such as "ﬁ" are one glyph in the PDF but two letters in a word.
# Replacing them makes search and embeddings much more reliable.
_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_UNICODE_SPACES = re.compile(r"[\u2000-\u200a\u202f\u205f\u3000]")
_MANY_SPACES = re.compile(r"[ ]{2,}")
_MANY_NEWLINES = re.compile(r"\n{3,}")

# "trans-\nformer" is one word split across lines. "state-\nof-the-art" is a
# real hyphen, so the small connector list below keeps that hyphen.
_HYPHEN_BREAK = re.compile(r"([A-Za-z]{2,})-[ \t]*\n([a-z][a-z-]{2,})")
_CONNECTORS = frozenset(
    {
        "and",
        "as",
        "at",
        "between",
        "by",
        "de",
        "for",
        "from",
        "in",
        "into",
        "of",
        "on",
        "or",
        "over",
        "per",
        "the",
        "to",
        "under",
        "van",
        "via",
        "von",
        "with",
    }
)

_JUNK_TITLE = re.compile(
    r"^(arxiv|doi|https?://|www\.|proceedings|journal|volume|conference|"
    r"copyright|abstract|keywords|preprint)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z0-9]+(?:['\u2019\-][A-Za-z0-9]+)*")


def validate_pdf_bytes(
    data: bytes,
    *,
    file_name: str,
    max_upload_mb: int,
) -> None:
    """Check the file before PyMuPDF sees it.

    Raises one of the PDFValidationError subclasses with a message that can be
    shown directly to the user.
    """
    name = _safe_file_name(file_name)

    if not name.lower().endswith(".pdf"):
        raise UnsupportedFileTypeError(f"'{name}' is not a PDF. Choose a .pdf file.")

    if not data:
        raise EmptyPDFError(f"'{name}' is empty.")

    limit_bytes = max_upload_mb * 1024 * 1024
    if len(data) > limit_bytes:
        size_mb = len(data) / (1024 * 1024)
        raise PDFTooLargeError(
            f"'{name}' is {size_mb:.1f} MB. The limit is {max_upload_mb} MB."
        )

    # Every real PDF starts with "%PDF-" near the beginning of the file.
    if b"%PDF-" not in data[:1024]:
        raise UnsupportedFileTypeError(
            f"'{name}' does not look like a valid PDF. Choose a real PDF file."
        )


def clean_text(raw: str) -> str:
    """Normalise extracted text without throwing away paragraph structure.

    Steps: unify line endings, repair ligatures and soft hyphens, join words
    broken across lines, remove control characters, collapse repeated spaces
    and blank lines, and trim each line.
    """
    if not raw:
        return ""

    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00ad\n", "-\n").replace("\u00ad", "")
    text = text.translate(_LIGATURES)
    text = (
        text.replace("\u00a0", " ")
        .replace("\t", " ")
        .replace("\f", "\n")
        .replace("\v", " ")
    )
    text = _CONTROL_CHARS.sub("", text)
    text = _ZERO_WIDTH.sub("", text)
    text = _UNICODE_SPACES.sub(" ", text)
    text = _HYPHEN_BREAK.sub(_join_hyphen, text)

    lines = [_MANY_SPACES.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def extract_pdf(
    data: bytes,
    *,
    file_name: str,
    max_upload_mb: int,
) -> ExtractedPaper:
    """Validate and read a PDF.

    Returns one ExtractedPaper with a PageText per page. Raises a PDFError
    subclass when the file should be rejected for a reason the user can fix.
    """
    name = _safe_file_name(file_name)
    validate_pdf_bytes(data, file_name=name, max_upload_mb=max_upload_mb)
    file_hash = hashlib.sha256(data).hexdigest()

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as exc:
        raise CorruptPDFError(
            f"'{name}' is damaged or is not a valid PDF. Try another file."
        ) from exc

    try:
        if document.needs_pass:
            raise EncryptedPDFError(
                f"'{name}' is password-protected. Remove the password and upload it again."
            )

        if document.page_count == 0:
            raise EmptyPDFError(f"'{name}' has no pages.")

        pages = tuple(
            _extract_page(document, page_index, name)
            for page_index in range(document.page_count)
        )

        full_text = "\n\n".join(page.text for page in pages if page.text).strip()
        char_count = len(full_text)
        pages_with_text = sum(
            1 for page in pages if len(page.text.strip()) >= MIN_PAGE_CHARS
        )

        _check_text_layer(name, document.page_count, char_count, pages_with_text)

        title = _guess_title(document, pages, name)
        word_count = len(_WORD.findall(full_text))

        return ExtractedPaper(
            file_name=name,
            file_hash=file_hash,
            file_size=len(data),
            title=title,
            page_count=document.page_count,
            pages=pages,
            full_text=full_text,
            word_count=word_count,
            char_count=char_count,
            pages_with_text=pages_with_text,
        )
    finally:
        document.close()


def _extract_page(document: pymupdf.Document, page_index: int, file_name: str) -> PageText:
    """Read one page and clean it. Page numbers are 1-based for citations."""
    try:
        raw = document.load_page(page_index).get_text("text", sort=True)
    except Exception as exc:
        raise PDFExtractionError(
            f"Could not read page {page_index + 1} of '{file_name}'."
        ) from exc
    return PageText(page_number=page_index + 1, text=clean_text(raw))


def _check_text_layer(
    file_name: str,
    page_count: int,
    char_count: int,
    pages_with_text: int,
) -> None:
    """Reject scans and PDFs whose text layer is mostly empty."""
    if char_count < MIN_TEXT_CHARS or pages_with_text == 0:
        raise ScannedPDFError(
            f"'{file_name}' has no selectable text. It looks like a scan; "
            "run OCR first, then upload the searchable PDF."
        )

    coverage = pages_with_text / page_count
    if coverage < MIN_TEXT_PAGE_RATIO:
        raise ScannedPDFError(
            f"Only {pages_with_text} of {page_count} pages in '{file_name}' contain "
            "selectable text. The file looks mostly scanned; run OCR first."
        )


def _guess_title(
    document: pymupdf.Document,
    pages: tuple[PageText, ...],
    file_name: str,
) -> str:
    """Prefer the PDF metadata title, then the largest text on page one."""
    metadata = document.metadata or {}
    metadata_title = _single_line(str(metadata.get("title") or ""))
    if _usable_title(metadata_title, file_name):
        return _truncate_title(metadata_title)

    font_title = _title_from_fonts(document, file_name)
    if font_title:
        return _truncate_title(font_title)

    if pages:
        for line in pages[0].text.splitlines():
            candidate = line.strip()
            if (
                _usable_title(candidate, file_name)
                and 3 <= len(candidate.split()) <= 25
                and len(candidate) >= 15
            ):
                return _truncate_title(candidate)

    fallback = Path(file_name).stem.replace("_", " ").replace("-", " ").strip()
    return _truncate_title(fallback or "Untitled paper")


def _title_from_fonts(document: pymupdf.Document, file_name: str) -> str:
    """Find the largest font size on page one and join those lines."""
    try:
        page_dict = document.load_page(0).get_text("dict", sort=True)
    except Exception:
        return ""

    sized_lines: list[tuple[float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(str(span.get("text", "")) for span in spans).strip()
            if not text:
                continue
            size = max((float(span.get("size", 0.0)) for span in spans), default=0.0)
            sized_lines.append((size, text))

    if not sized_lines:
        return ""

    largest = max(size for size, _ in sized_lines)
    if largest <= 0:
        return ""

    candidates: list[str] = []
    for size, text in sized_lines:
        if size >= largest - 0.6:
            candidates.append(text)
        elif candidates:
            break

    title = _single_line(" ".join(candidates))
    if _usable_title(title, file_name) and len(title.split()) >= 2:
        return title
    return ""


def _join_hyphen(match: re.Match[str]) -> str:
    """Join a word split across a line, unless the next piece is a connector."""
    left, right = match.group(1), match.group(2)
    first_piece = right.split("-", 1)[0].lower()
    if first_piece in _CONNECTORS:
        return f"{left}-{right}"
    return f"{left}{right}"


def _safe_file_name(file_name: str) -> str:
    """Keep only the final name and strip Windows or POSIX folder prefixes."""
    name = str(file_name).replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(character for character in name if character.isprintable()).strip()
    return name or "document.pdf"


def _single_line(text: str) -> str:
    """Clean text and flatten it to one line for a title."""
    return _MANY_SPACES.sub(" ", clean_text(text).replace("\n", " ")).strip()


def _usable_title(text: str, file_name: str) -> bool:
    """Reject empty, generic, or obviously non-title metadata."""
    candidate = text.strip()
    if len(candidate) < 4 or candidate.isdigit():
        return False

    lowered = candidate.lower()
    if lowered in {"untitled", "untitled document", "document", "microsoft word"}:
        return False
    if lowered.startswith("microsoft word -"):
        return False
    if lowered.endswith((".pdf", ".doc", ".docx", ".tex", ".dvi")):
        return False
    if Path(file_name).stem.lower() == lowered:
        return False
    if _JUNK_TITLE.match(candidate):
        return False
    return True


def _truncate_title(title: str) -> str:
    """Keep titles short enough for the sidebar and stats strip."""
    cleaned = _MANY_SPACES.sub(" ", title).strip(" .:;-\u2013\u2014")
    if not cleaned:
        return "Untitled paper"
    if len(cleaned) <= MAX_TITLE_CHARS:
        return cleaned
    return cleaned[: MAX_TITLE_CHARS - 3].rstrip() + "..."
