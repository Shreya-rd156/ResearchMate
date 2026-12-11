"""Build a bounded, numbered context block from retrieved chunks.

The context is plain text with one numbered block per passage. Phase 7 can pass
that text to an LLM, and Phase 8 can use the matching `ContextSource` records to
show verified citations. No Streamlit code lives here.

The budget is measured in characters. A rough token budget is also enforced
with the common four-characters-per-token estimate, so context cannot grow past
the configured limit even when chunk sizes change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from core.chunker import MIN_CHUNK_CHARS
from core.retrieval import RetrievalResult

CHARS_PER_TOKEN = 4
_MIN_TRUNCATED_CHARS = max(MIN_CHUNK_CHARS, 60)


@dataclass(frozen=True)
class ContextSource:
    """One passage that went into the context, with citation metadata intact."""

    citation_id: int
    chunk_id: str
    paper_name: str
    title: str
    page_number: int
    section: str
    file_hash: str
    text: str
    similarity: float
    rank: int

    @property
    def citation_label(self) -> str:
        """Short label that a later answer can show next to a claim."""
        return f"[{self.citation_id}] {self.paper_name}, p.{self.page_number}"

    def to_dict(self) -> dict:
        """Return UI/citation-friendly fields without losing the source text."""
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "paper_name": self.paper_name,
            "title": self.title,
            "page_number": self.page_number,
            "section": self.section,
            "file_hash": self.file_hash,
            "text": self.text,
            "snippet": self.text[:400],
            "similarity": self.similarity,
            "rank": self.rank,
        }


@dataclass(frozen=True)
class RAGContext:
    """The prepared prompt context plus the sources used to build it."""

    text: str
    sources: tuple[ContextSource, ...]
    char_count: int
    estimated_tokens: int
    truncated: bool

    @property
    def is_empty(self) -> bool:
        return not self.sources


class ContextBuilder:
    """Format retrieved passages into a context block within a fixed budget."""

    def __init__(self, *, max_chars: int, max_tokens: int | None = None) -> None:
        if max_chars < 1:
            raise ValueError("max_chars must be at least 1.")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be at least 1 when provided.")

        self.max_chars = int(max_chars)
        self.max_tokens = (
            int(max_tokens)
            if max_tokens is not None
            else max(1, self.max_chars // CHARS_PER_TOKEN)
        )
        self.char_budget = min(self.max_chars, self.max_tokens * CHARS_PER_TOKEN)

    def build(self, results: Iterable[RetrievalResult]) -> RAGContext:
        """Create one context string and a matching tuple of source records."""
        results = list(results)
        if not results:
            return RAGContext("", (), 0, 0, False)

        blocks: list[str] = []
        sources: list[ContextSource] = []
        used_chars = 0
        truncated = False

        for result in results:
            separator = 2 if blocks else 0
            citation_id = len(sources) + 1
            built = self._build_block(
                result,
                citation_id=citation_id,
                used_chars=used_chars + separator,
            )
            if built is None:
                truncated = True
                break

            block, source_text, block_truncated = built
            used_chars += separator + len(block)
            blocks.append(block)
            sources.append(
                ContextSource(
                    citation_id=citation_id,
                    chunk_id=result.chunk_id,
                    paper_name=result.paper_name,
                    title=result.title,
                    page_number=result.page_number,
                    section=result.section,
                    file_hash=result.file_hash,
                    text=source_text,
                    similarity=result.similarity,
                    rank=result.rank,
                )
            )
            if block_truncated:
                truncated = True
                break

        text = "\n\n".join(blocks)
        return RAGContext(
            text=text,
            sources=tuple(sources),
            char_count=len(text),
            estimated_tokens=_estimate_tokens(text),
            truncated=truncated or len(sources) < len(results),
        )

    def _build_block(
        self,
        result: RetrievalResult,
        *,
        citation_id: int,
        used_chars: int,
    ) -> tuple[str, str, bool] | None:
        """Build one numbered block, truncating its text if the budget is tight."""
        header = _header(result, citation_id)
        available = self.char_budget - used_chars
        text_budget = available - len(header)

        text = result.chunk.text
        if len(text) <= text_budget:
            return f"{header}{text}", text, False
        if text_budget < _MIN_TRUNCATED_CHARS:
            return None

        shortened = _truncate(text, text_budget)
        if len(shortened) < _MIN_TRUNCATED_CHARS:
            return None
        return f"{header}{shortened}", shortened, True


def _header(result: RetrievalResult, citation_id: int) -> str:
    """Citation-ready heading placed before each passage."""
    location = f"[{citation_id}] {result.paper_name} | page {result.page_number}"
    if result.section:
        location += f" | {result.section}"
    return f"{location}\nTitle: {result.title}\nText: "


def _truncate(text: str, limit: int) -> str:
    """Trim text at a word boundary and mark that it was shortened."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit == 1:
        return "\u2026"

    cut = text[: limit - 1]
    boundary = max(cut.rfind(" "), cut.rfind("\n"))
    if boundary >= int((limit - 1) * 0.6):
        cut = cut[:boundary]
    return cut.rstrip() + "\u2026"


def _estimate_tokens(text: str) -> int:
    """Estimate tokens conservatively from the number of characters."""
    return int(math.ceil(len(text) / CHARS_PER_TOKEN)) if text else 0
