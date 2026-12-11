"""Turn one paper into chunks and embeddings, then merge papers into one store.

Chunking is cheap. Embedding is the slow part, so each paper's vectors are kept
in the UI session. Adding a second paper only embeds the new paper, then the
FAISS store is rebuilt from the cached vectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from core.chunker import Chunk, chunk_paper
from core.embeddings import embed_texts
from core.exceptions import EmbeddingError, IndexingError, ResearchMateError
from core.vector_store import VectorStore

EmbedFunction = Callable[[list[str], str], np.ndarray]


@dataclass(frozen=True)
class PaperVectors:
    """A paper's chunks and their embedding vectors."""

    chunks: tuple[Chunk, ...]
    vectors: np.ndarray
    model_name: str

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def index_paper(
    paper: dict,
    *,
    chunk_size: int,
    chunk_overlap: int,
    model_name: str,
    embed: EmbedFunction | None = None,
) -> PaperVectors:
    """Chunk one paper and embed every chunk."""
    chunks = chunk_paper(
        paper,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise IndexingError(
            f"'{paper.get('paper_name') or paper.get('title') or 'The paper'}' "
            "did not contain enough readable text to index."
        )

    embed_function = embed or _default_embed
    try:
        vectors = embed_function([chunk.text for chunk in chunks], model_name)
    except ResearchMateError:
        raise
    except Exception as exc:
        raise IndexingError(
            "The embedding step failed. Retry indexing; if it continues, "
            "check the embedding model in .env."
        ) from exc

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks) or matrix.shape[1] == 0:
        raise EmbeddingError(
            "The embedding model returned an unexpected vector shape. "
            "Check EMBEDDING_MODEL in .env, then retry indexing."
        )

    return PaperVectors(
        chunks=tuple(chunks),
        vectors=matrix,
        model_name=model_name,
    )


def build_vector_store(
    per_paper: dict[str, PaperVectors],
    *,
    paper_meta: list[dict] | None = None,
) -> VectorStore:
    """Merge cached paper vectors into one FAISS store in library order."""
    chunks: list[Chunk] = []
    matrices: list[np.ndarray] = []
    model_names: set[str] = set()

    for bundle in per_paper.values():
        chunks.extend(bundle.chunks)
        matrices.append(bundle.vectors)
        model_names.add(bundle.model_name)

    if not chunks:
        raise IndexingError("There are no indexed papers to search.")
    if len(model_names) > 1:
        raise IndexingError(
            "The library contains chunks from different embedding models. "
            "Remove the papers and add them again with one model."
        )

    try:
        matrix = np.vstack(matrices)
    except ValueError as exc:
        raise IndexingError("The cached paper vectors have incompatible shapes.") from exc

    return VectorStore(
        chunks,
        matrix,
        model_name=next(iter(model_names)),
        paper_meta=paper_meta,
    )


def paper_manifest_entry(paper: dict, chunk_count: int) -> dict:
    """Keep only the small, JSON-friendly paper fields needed by the manifest."""
    return {
        "file_hash": str(paper.get("file_hash") or ""),
        "file_name": str(paper.get("file_name") or ""),
        "paper_name": str(paper.get("paper_name") or ""),
        "title": str(paper.get("title") or ""),
        "page_count": _as_int(paper.get("page_count")),
        "word_count": _as_int(paper.get("word_count")),
        "char_count": _as_int(paper.get("char_count")),
        "pages_with_text": _as_int(paper.get("pages_with_text")),
        "file_size": _as_int(paper.get("file_size")),
        "chunk_count": int(chunk_count),
    }


def save_vector_store(store: VectorStore, directory: Path) -> None:
    """Persist the index, converting filesystem problems into a friendly error."""
    try:
        store.save(directory)
    except OSError as exc:
        raise IndexingError(
            "The search index was built, but it could not be saved to data/index. "
            "Check that the folder is writable, then retry."
        ) from exc


def _default_embed(texts: list[str], model_name: str) -> np.ndarray:
    return embed_texts(texts, model_name=model_name)


def _as_int(value: object) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
