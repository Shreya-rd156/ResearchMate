"""Lazy loading for the local sentence-transformers embedding model.

The model is loaded on the first index and reused for the rest of the process.
The first run downloads `all-MiniLM-L6-v2` (about 80 MB), so it can take longer
than later runs. Vectors are normalised so FAISS inner product equals cosine
similarity.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from core.exceptions import EmbeddingError

logger = logging.getLogger("researchmate")

_model_cache: dict[str, Any] = {}


def get_embedding_model(model_name: str) -> Any:
    """Return a cached SentenceTransformer, loading it if needed."""
    if model_name not in _model_cache:
        logger.info("Loading embedding model %s", model_name)
        try:
            from sentence_transformers import SentenceTransformer

            _model_cache[model_name] = SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"The embedding model '{model_name}' could not be loaded. "
                "The first run needs an internet connection to download it. "
                "Check the connection, then retry indexing."
            ) from exc
    return _model_cache[model_name]


def embed_texts(
    texts: list[str],
    *,
    model_name: str,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode text into normalised float32 vectors for FAISS."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model(model_name)
    try:
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError(
            f"The embedding model '{model_name}' could not encode the extracted text. "
            "Retry indexing; if the problem continues, try another PDF."
        ) from exc

    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] != len(texts) or array.shape[1] == 0:
        raise EmbeddingError(
            "The embedding model returned an unexpected vector shape. "
            "Check EMBEDDING_MODEL in .env, then retry indexing."
        )
    return array


def clear_model_cache() -> None:
    """Release loaded models. Tests use this; the app normally never needs it."""
    _model_cache.clear()
