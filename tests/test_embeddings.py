"""Tests for the lazy embedding wrapper, using a fake model (no downloads)."""

from __future__ import annotations

import numpy as np
import pytest

import core.embeddings as embeddings
from core.exceptions import EmbeddingError


@pytest.fixture(autouse=True)
def _clear_cache():
    embeddings.clear_model_cache()
    yield
    embeddings.clear_model_cache()


class FakeModel:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[list[str], dict]] = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        return np.ones((len(texts), 3), dtype=np.float32)


def test_embed_texts_requests_normalised_float_vectors(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda name: model)

    vectors = embeddings.embed_texts(
        ["first passage", "second passage"],
        model_name="fake-model",
        batch_size=7,
    )

    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32
    texts, kwargs = model.calls[0]
    assert texts == ["first passage", "second passage"]
    assert kwargs["batch_size"] == 7
    assert kwargs["normalize_embeddings"] is True
    assert kwargs["convert_to_numpy"] is True
    assert kwargs["show_progress_bar"] is False


def test_empty_input_returns_an_empty_matrix_without_loading(monkeypatch):
    def unexpected(name):
        raise AssertionError("The model should not load for empty input.")

    monkeypatch.setattr(embeddings, "get_embedding_model", unexpected)

    vectors = embeddings.embed_texts([], model_name="fake-model")

    assert vectors.shape == (0, 0)
    assert vectors.dtype == np.float32


def test_model_load_failure_is_a_friendly_embedding_error(monkeypatch):
    class BrokenSentenceTransformer:
        def __init__(self, name):
            raise OSError("no network")

    monkeypatch.setattr(
        "sentence_transformers.SentenceTransformer",
        BrokenSentenceTransformer,
    )

    with pytest.raises(EmbeddingError, match="first run needs an internet connection"):
        embeddings.get_embedding_model("missing-model")


def test_model_is_loaded_once_and_reused(monkeypatch):
    loads = {"count": 0}

    class CountingModel:
        def __init__(self, name):
            loads["count"] += 1

    monkeypatch.setattr("sentence_transformers.SentenceTransformer", CountingModel)

    first = embeddings.get_embedding_model("cached-model")
    second = embeddings.get_embedding_model("cached-model")

    assert first is second
    assert loads["count"] == 1


def test_encode_failure_is_a_friendly_embedding_error(monkeypatch):
    model = FakeModel(error=RuntimeError("boom"))
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda name: model)

    with pytest.raises(EmbeddingError, match="could not encode"):
        embeddings.embed_texts(["text"], model_name="fake-model")


def test_wrong_vector_shape_is_rejected(monkeypatch):
    model = FakeModel(result=np.array([1.0, 2.0, 3.0], dtype=np.float32))
    monkeypatch.setattr(embeddings, "get_embedding_model", lambda name: model)

    with pytest.raises(EmbeddingError, match="unexpected vector shape"):
        embeddings.embed_texts(["text"], model_name="fake-model")
