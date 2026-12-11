"""Rank the indexed chunks for a question, with similarity and MMR search.

This module is deliberately independent of Streamlit. The caller supplies a
query vector and the existing `VectorStore`; this module filters weak matches
and returns chunks that still carry their paper, page, section and file hash.

MMR (Maximum Marginal Relevance) is a re-ranking step. Plain similarity search
often returns several passages that say almost the same thing. MMR picks the
best passage first, then weighs each remaining passage by:

    relevance to the question - similarity to passages already chosen

That small penalty for repetition makes the final context more diverse while
still preferring passages that answer the question.
"""

from __future__ import annotations

import logging
import re

import numpy as np

from core.chunker import Chunk, MIN_CHUNK_CHARS
from core.vector_store import SearchHit, VectorStore

logger = logging.getLogger("researchmate")

_WORD_CHARS = re.compile(r"[A-Za-z0-9]")


class RetrievalResult:
    """A ranked chunk plus the scores used to choose it.

    Keeping the original `Chunk` means later phases can build verified
    citations without looking anything up again.
    """

    __slots__ = ("chunk", "similarity", "rank", "mmr_score")

    def __init__(
        self,
        chunk: Chunk,
        *,
        similarity: float,
        rank: int,
        mmr_score: float | None = None,
    ) -> None:
        self.chunk = chunk
        self.similarity = float(similarity)
        self.rank = int(rank)
        self.mmr_score = None if mmr_score is None else float(mmr_score)

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def paper_name(self) -> str:
        return self.chunk.paper_name

    @property
    def title(self) -> str:
        return self.chunk.title

    @property
    def page_number(self) -> int:
        return self.chunk.page_number

    @property
    def section(self) -> str:
        return self.chunk.section

    @property
    def file_hash(self) -> str:
        return self.chunk.file_hash

    def __repr__(self) -> str:
        return (
            "RetrievalResult("
            f"paper={self.paper_name!r}, page={self.page_number}, "
            f"section={self.section!r}, similarity={self.similarity:.3f}, "
            f"rank={self.rank})"
        )


def similarity_search(
    store: VectorStore,
    query_vector: np.ndarray,
    *,
    top_k: int,
    similarity_threshold: float,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
) -> list[RetrievalResult]:
    """Return the closest useful chunks above the similarity threshold."""
    _validate_search_options(
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        min_chunk_chars=min_chunk_chars,
    )
    hits = _filtered_hits(
        store,
        query_vector,
        pool_size=top_k,
        similarity_threshold=similarity_threshold,
        min_chunk_chars=min_chunk_chars,
    )
    return [
        RetrievalResult(chunk=hit.chunk, similarity=hit.score, rank=rank)
        for rank, hit in enumerate(hits[:top_k], start=1)
    ]


def mmr_search(
    store: VectorStore,
    query_vector: np.ndarray,
    *,
    top_k: int,
    similarity_threshold: float,
    lambda_mult: float = 0.6,
    candidate_k: int | None = None,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
) -> list[RetrievalResult]:
    """Return up to `top_k` relevant chunks, re-ranked for diversity with MMR."""
    _validate_search_options(
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        min_chunk_chars=min_chunk_chars,
    )
    if not 0.0 <= lambda_mult <= 1.0:
        raise ValueError("lambda_mult must be between 0 and 1.")

    pool_size = top_k if candidate_k is None else int(candidate_k)
    if pool_size < 1:
        raise ValueError("candidate_k must be at least 1.")
    pool_size = max(pool_size, top_k)

    candidates = _filtered_hits(
        store,
        query_vector,
        pool_size=pool_size,
        similarity_threshold=similarity_threshold,
        min_chunk_chars=min_chunk_chars,
    )
    if not candidates:
        return []

    vectors = _normalise_rows(
        store.reconstruct([hit.vector_index for hit in candidates])
    )
    remaining = list(range(len(candidates)))
    selected: list[RetrievalResult] = []
    selected_vectors: list[np.ndarray] = []

    while remaining and len(selected) < top_k:
        if not selected_vectors:
            best_position = max(
                remaining,
                key=lambda position: candidates[position].score,
            )
            best_value = float(candidates[best_position].score)
        else:
            best_position = -1
            best_value = float("-inf")
            for position in remaining:
                relevance = float(candidates[position].score)
                overlap = max(
                    float(np.dot(vectors[position], chosen))
                    for chosen in selected_vectors
                )
                value = lambda_mult * relevance - (1.0 - lambda_mult) * overlap
                if value > best_value:
                    best_value = value
                    best_position = position

        remaining.remove(best_position)
        hit = candidates[best_position]
        selected_vectors.append(vectors[best_position])
        selected.append(
            RetrievalResult(
                chunk=hit.chunk,
                similarity=hit.score,
                rank=len(selected) + 1,
                mmr_score=best_value,
            )
        )

    return selected


def retrieve(
    store: VectorStore,
    query_vector: np.ndarray,
    *,
    top_k: int,
    similarity_threshold: float,
    use_mmr: bool = True,
    lambda_mult: float = 0.6,
    candidate_k: int | None = None,
    min_chunk_chars: int = MIN_CHUNK_CHARS,
) -> list[RetrievalResult]:
    """Choose similarity search or MMR search from one small entry point."""
    if use_mmr:
        return mmr_search(
            store,
            query_vector,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            lambda_mult=lambda_mult,
            candidate_k=candidate_k,
            min_chunk_chars=min_chunk_chars,
        )
    return similarity_search(
        store,
        query_vector,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
        min_chunk_chars=min_chunk_chars,
    )


def _filtered_hits(
    store: VectorStore,
    query_vector: np.ndarray,
    *,
    pool_size: int,
    similarity_threshold: float,
    min_chunk_chars: int,
) -> list[SearchHit]:
    """Search FAISS, then remove weak, empty and duplicate passages."""
    if store is None or len(store) == 0:
        return []

    query = _normalise_vector(query_vector)
    hits = store.search(query, top_k=pool_size)
    filtered: list[SearchHit] = []
    seen_text: set[str] = set()

    for hit in hits:
        if hit.score < similarity_threshold:
            continue
        if not _is_usable_chunk(hit.chunk, min_chunk_chars):
            continue
        fingerprint = " ".join(hit.chunk.text.lower().split())
        if fingerprint in seen_text:
            continue
        seen_text.add(fingerprint)
        filtered.append(hit)

    logger.debug(
        "Retrieval filtered %d FAISS hits to %d useful hits (threshold=%.2f)",
        len(hits),
        len(filtered),
        similarity_threshold,
    )
    return filtered


def _normalise_vector(vector: np.ndarray) -> np.ndarray:
    """Turn a query vector into a unit-length float32 vector."""
    query = np.asarray(vector, dtype=np.float32).reshape(-1)
    if query.size == 0:
        raise ValueError("query_vector must not be empty.")
    norm = float(np.linalg.norm(query))
    if norm == 0.0:
        raise ValueError("query_vector must not be all zeros.")
    return query / norm


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalise stored vectors before using dot products as cosine similarity."""
    rows = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return rows / norms


def _is_usable_chunk(chunk: Chunk, min_chunk_chars: int) -> bool:
    """Reject chunks that are too short or have no searchable word characters."""
    text = chunk.text.strip()
    if len(text) < min_chunk_chars:
        return False
    return len(_WORD_CHARS.findall(text)) >= min(10, min_chunk_chars)


def _validate_search_options(
    *,
    top_k: int,
    similarity_threshold: float,
    min_chunk_chars: int,
) -> None:
    """Fail early with a clear message when retrieval settings are invalid."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1.")
    if min_chunk_chars < 1:
        raise ValueError("min_chunk_chars must be at least 1.")
