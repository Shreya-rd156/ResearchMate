"""Split cleaned page text into overlapping chunks with citation metadata.

Chunks never cross a page boundary. That rule is what lets the chat cite an
exact paper and page later. A chunk is a small passage (by default about 900
characters) with a little overlap so a sentence cut at the end of one chunk
still appears at the start of the next.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

MIN_CHUNK_CHARS = 20
_BOUNDARY_FRACTION = 0.7
_BOUNDARY_SEPARATORS = ("\n\n", ". ", "? ", "! ", ".\n", "?\n", "!\n")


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

    def to_dict(self) -> dict:
        """Return a JSON-friendly representation for the saved index."""
        return asdict(self)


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
    for page_index, page in enumerate(pages):
        if not isinstance(page, dict):
            continue
        text = str(page.get("text") or "").strip()
        if not text:
            continue
        page_number = _as_int(page.get("page_number"), page_index + 1)
        for piece in _split_text(text, chunk_size, chunk_overlap):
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
                )
            )
    return chunks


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
