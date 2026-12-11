"""Split cleaned page text into overlapping chunks with citation metadata.

Chunks never cross a page boundary. That rule is what lets the chat cite an
exact paper and page later. A chunk is a small passage (by default about 900
characters) with a little overlap so a sentence cut at the end of one chunk
still appears at the start of the next. Common paper headings are detected so
each chunk also carries a section name (for example, "Methods").
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

MIN_CHUNK_CHARS = 20
_BOUNDARY_FRACTION = 0.7
_BOUNDARY_SEPARATORS = ("\n\n", ". ", "? ", "! ", ".\n", "?\n", "!\n")

_SECTION_ALIASES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "related work": "Related Work",
    "related works": "Related Work",
    "related studies": "Related Work",
    "background": "Background",
    "literature review": "Literature Review",
    "problem statement": "Problem Statement",
    "methodology": "Methodology",
    "method": "Methods",
    "methods": "Methods",
    "materials and methods": "Methods",
    "approach": "Approach",
    "proposed method": "Proposed Method",
    "proposed approach": "Proposed Approach",
    "system model": "System Model",
    "experimental setup": "Experimental Setup",
    "experiments": "Experiments",
    "experimental results": "Results",
    "evaluation": "Evaluation",
    "results": "Results",
    "results and discussion": "Results and Discussion",
    "results and limitations": "Results and Limitations",
    "results and analysis": "Results and Analysis",
    "discussion": "Discussion",
    "analysis": "Analysis",
    "limitations": "Limitations",
    "limitations and future work": "Limitations and Future Work",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "summary": "Summary",
    "future work": "Future Work",
    "references": "References",
    "bibliography": "References",
    "appendix": "Appendix",
    "acknowledgements": "Acknowledgements",
    "acknowledgments": "Acknowledgements",
}


@dataclass(frozen=True)
class Chunk:
    """One passage from one page, ready for embedding and citation."""

    chunk_id: str
    paper_hash: str
    paper_name: str
    title: str
    page_number: int
    chunk_index: int
    text: str
    char_count: int
    section: str = ""

    @property
    def file_hash(self) -> str:
        """The uploaded file's SHA-256 hash, kept under both field names."""
        return self.paper_hash

    def to_dict(self) -> dict:
        """Return a JSON-friendly representation for the saved index."""
        payload = asdict(self)
        payload["file_hash"] = self.paper_hash
        return payload


def chunk_paper(
    paper: dict,
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Turn a paper state dictionary into page-safe overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be zero or more, and smaller than chunk_size.")

    file_hash = str(paper.get("file_hash") or "").strip()
    if not file_hash:
        raise ValueError("paper is missing file_hash.")

    paper_name = str(
        paper.get("paper_name") or paper.get("file_name") or "Untitled paper"
    ).strip()
    title = str(paper.get("title") or paper_name).strip()
    pages = paper.get("pages") or []

    chunks: list[Chunk] = []
    current_section = "Body"
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict):
            continue
        text = str(page.get("text") or "").strip()
        if not text:
            continue
        page_number = _as_int(page.get("page_number"), page_index + 1)
        sections = _split_page_sections(
            text,
            default_section=current_section,
            front_matter_section="Front Matter" if page_index == 0 else None,
        )
        for section_name, section_text in sections:
            for piece in _split_text(section_text, chunk_size, chunk_overlap):
                chunk_index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=f"{file_hash[:12]}-p{page_number}-c{chunk_index}",
                        paper_hash=file_hash,
                        paper_name=paper_name,
                        title=title,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        text=piece,
                        char_count=len(piece),
                        section=section_name,
                    )
                )
        if sections:
            current_section = sections[-1][0]
    return chunks


def _split_page_sections(
    text: str,
    *,
    default_section: str,
    front_matter_section: str | None = None,
) -> list[tuple[str, str]]:
    """Split a page at detected headings while keeping the heading text."""
    headings = _find_headings(text)
    if not headings:
        return [(default_section, text)]

    sections: list[tuple[str, str]] = []
    start = 0
    current_section = default_section
    is_first_heading = True

    for offset, heading in headings:
        if offset > start:
            block = text[start:offset].strip()
            if block:
                label = (
                    front_matter_section
                    if is_first_heading and front_matter_section
                    else current_section
                )
                sections.append((label, block))
        current_section = heading
        start = offset
        is_first_heading = False

    block = text[start:].strip()
    if block:
        sections.append((current_section, block))
    return sections or [(default_section, text)]


def _find_headings(text: str) -> list[tuple[int, str]]:
    """Return character offsets and canonical names for likely headings."""
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        name = _heading_name(line.rstrip("\r\n"))
        if name:
            headings.append((offset, name))
        offset += len(line)
    return headings


def _heading_name(raw_line: str) -> str:
    """Recognise short, standalone academic section headings."""
    line = re.sub(r"\s+", " ", raw_line).strip()
    if not line or len(line) > 80:
        return ""

    line = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", line).strip()
    if not line:
        return ""

    candidate = line.rstrip(" .:;-\u2013\u2014")
    key = re.sub(r"[^a-z0-9 ]+", " ", candidate.lower())
    key = re.sub(r"\s+", " ", key).strip()
    return _SECTION_ALIASES.get(key, "")


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split one page, preferring a sentence end inside the last part."""
    if len(text) <= chunk_size:
        return [text] if len(text) >= MIN_CHUNK_CHARS else []

    pieces: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            end = _find_boundary(text, start, end)

        piece = text[start:end].strip()
        if piece:
            if len(piece) < MIN_CHUNK_CHARS and pieces:
                pieces[-1] = f"{pieces[-1]} {piece}".strip()
            elif len(piece) >= MIN_CHUNK_CHARS:
                pieces.append(piece)

        if end >= text_length:
            break

        next_start = max(end - chunk_overlap, start + 1)
        next_start = _align_start(text, next_start)
        start = next_start

    return pieces


def _find_boundary(text: str, start: int, end: int) -> int:
    """Choose the latest sentence or paragraph end in the useful window."""
    floor = start + max(MIN_CHUNK_CHARS, int((end - start) * _BOUNDARY_FRACTION))
    if floor >= end:
        return end

    best = -1
    for separator in _BOUNDARY_SEPARATORS:
        found = text.rfind(separator, floor, end)
        if found != -1:
            best = max(best, found + len(separator))
    return best if best > start else end


def _align_start(text: str, start: int) -> int:
    """Move a chunk start forward if it landed inside a word because of overlap."""
    if start <= 0 or start >= len(text):
        return start
    if not (text[start - 1].isalnum() and text[start].isalnum()):
        return start
    space = text.find(" ", start, min(start + 30, len(text)))
    return space + 1 if space != -1 else start


def _as_int(value: object, default: int) -> int:
    """Read an integer without crashing on missing page metadata."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
