"""Connect query embedding, retrieval and context preparation.

This is the RAG preparation pipeline, not the answer generator. It returns the
context text and the source records that Phase 7 will give to an LLM. Keeping
this layer separate means retrieval can be tested without a model and citations
can be checked without trusting generated prose.

No Streamlit import belongs in this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from core.context import ContextBuilder, RAGContext
from core.embeddings import embed_texts
from core.exceptions import ResearchMateError, RetrievalError
from core.retrieval import RetrievalResult, retrieve
from core.vector_store import VectorStore

if TYPE_CHECKING:
    from config import Settings

logger = logging.getLogger("researchmate")

EmbedFunction = Callable[[list[str], str], np.ndarray]


@dataclass(frozen=True)
class RAGConfig:
    """Retrieval and context settings for one pipeline instance."""

    top_k: int = 5
    similarity_threshold: float = 0.35
    use_mmr: bool = True
    mmr_lambda: float = 0.6
    mmr_candidate_k: int = 20
    max_context_chars: int = 12000
    max_context_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1.")
        if not 0.0 <= self.mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1.")
        if self.mmr_candidate_k < 1:
            raise ValueError("mmr_candidate_k must be at least 1.")
        if self.max_context_chars < 1:
            raise ValueError("max_context_chars must be at least 1.")
        if self.max_context_tokens is not None and self.max_context_tokens < 1:
            raise ValueError("max_context_tokens must be at least 1 when provided.")

    @classmethod
    def from_settings(cls, settings: "Settings") -> "RAGConfig":
        """Build the pipeline configuration from the app's settings object."""
        return cls(
            top_k=settings.top_k,
            similarity_threshold=settings.similarity_threshold,
            use_mmr=True,
            mmr_lambda=settings.mmr_lambda,
            mmr_candidate_k=settings.mmr_candidate_k,
            max_context_chars=settings.max_context_chars,
        )


class RAGPipeline:
    """Embed a question, retrieve passages and prepare a bounded context."""

    def __init__(
        self,
        store: VectorStore | None,
        *,
        model_name: str,
        config: RAGConfig,
        embed: EmbedFunction | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        if not str(model_name or "").strip():
            raise ValueError("model_name must not be empty.")

        self.store = store
        self.model_name = str(model_name).strip()
        self.config = config
        self._embed = embed or _default_embed
        self.context_builder = context_builder or ContextBuilder(
            max_chars=config.max_context_chars,
            max_tokens=config.max_context_tokens,
        )

    def retrieve(self, query: str) -> list[RetrievalResult]:
        """Return ranked passages for a question, or [] when nothing is relevant."""
        question = str(query or "").strip()
        if not question:
            raise RetrievalError("Enter a question before searching your papers.")
        if self.store is None:
            raise RetrievalError(
                "The search index is not ready. Upload and index a paper first."
            )

        logger.debug("Embedding a question with %d characters", len(question))
        query_vector = self._embed_query(question)

        try:
            results = retrieve(
                self.store,
                query_vector,
                top_k=self.config.top_k,
                similarity_threshold=self.config.similarity_threshold,
                use_mmr=self.config.use_mmr,
                lambda_mult=self.config.mmr_lambda,
                candidate_k=self.config.mmr_candidate_k,
            )
        except ValueError as exc:
            logger.warning("Retrieval rejected the query vector: %s", exc)
            raise RetrievalError(
                "The question could not be matched to the search index. "
                "Rebuild the index and try again."
            ) from exc
        except Exception:
            logger.exception("Unexpected retrieval failure")
            raise RetrievalError(
                "Search failed unexpectedly. Check logs/app.log for details."
            ) from None

        logger.info(
            "Retrieved %d passages (mmr=%s, top_k=%d, threshold=%.2f)",
            len(results),
            self.config.use_mmr,
            self.config.top_k,
            self.config.similarity_threshold,
        )
        return results

    def build_context(self, results: list[RetrievalResult]) -> RAGContext:
        """Turn ranked passages into numbered, citation-ready context text."""
        try:
            context = self.context_builder.build(results)
        except Exception:
            logger.exception("Context construction failed")
            raise RetrievalError(
                "The retrieved passages could not be prepared for the model."
            ) from None

        logger.info(
            "Prepared context: sources=%d chars=%d tokens~%d truncated=%s",
            len(context.sources),
            context.char_count,
            context.estimated_tokens,
            context.truncated,
        )
        return context

    def prepare(self, query: str) -> RAGContext:
        """Run the whole retrieval-to-context pipeline for one question."""
        return self.build_context(self.retrieve(query))

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed one question and validate the model's output shape."""
        try:
            vectors = self._embed([query], self.model_name)
        except ResearchMateError as exc:
            logger.warning("Query embedding failed: %s", exc)
            raise RetrievalError(
                "The question could not be embedded. Check the embedding model "
                "and try again."
            ) from exc
        except Exception:
            logger.exception("Unexpected query embedding failure")
            raise RetrievalError(
                "The question could not be embedded. Check logs/app.log for details."
            ) from None

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != 1 or matrix.shape[1] == 0:
            logger.warning(
                "Query embedding returned shape %s",
                getattr(matrix, "shape", None),
            )
            raise RetrievalError(
                "The embedding model returned an unexpected question vector. "
                "Check EMBEDDING_MODEL in .env."
            )
        return matrix[0]


def _default_embed(texts: list[str], model_name: str) -> np.ndarray:
    return embed_texts(texts, model_name=model_name)
