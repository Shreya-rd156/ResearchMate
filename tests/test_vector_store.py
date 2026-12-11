"""Tests for the FAISS store, metadata round-trip and cosine search."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from core.chunker import Chunk
from core.exceptions import IndexingError
from core.vector_store import VectorStore, clear_index_files


def _chunk(text: str, index: int, page: int = 1) -> Chunk:
    return Chunk(
        chunk_id=f"hash-p{page}-c{index}",
        paper_hash="hash",
        paper_name="paper.pdf",
        title="Paper",
        page_number=page,
        chunk_index=index,
        text=text,
        char_count=len(text),
        section="Methods",
    )


def _store() -> VectorStore:
    chunks = [_chunk("alpha passage", 0, 1), _chunk("beta passage", 1, 2)]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    return VectorStore(
        chunks,
        vectors,
        model_name="fake-model",
        paper_meta=[{"file_hash": "hash", "title": "Paper"}],
    )


def test_search_returns_best_match_with_metadata():
    store = _store()

    hits = store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=2)

    assert len(hits) == 2
    assert hits[0].chunk.text == "alpha passage"
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].vector_index == 0
    assert hits[0].chunk.page_number == 1
    assert hits[1].chunk.text == "beta passage"
    assert hits[1].score == pytest.approx(0.0)
    assert hits[1].vector_index == 1


def test_reconstruct_returns_normalised_vectors_for_mmr():
    store = _store()

    vectors = store.reconstruct([0, 1])

    assert vectors.shape == (2, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], np.array([1.0, 0.0], dtype=np.float32))


def test_reconstruct_rejects_out_of_range_indices():
    store = _store()

    with pytest.raises(ValueError, match="outside"):
        store.reconstruct([99])


def test_vectors_and_queries_are_normalised_for_cosine_similarity():
    chunks = [_chunk("alpha", 0)]
    store = VectorStore(
        chunks,
        np.array([[3.0, 4.0]], dtype=np.float32),
        model_name="fake-model",
    )

    hits = store.search(np.array([30.0, 40.0], dtype=np.float32))

    assert hits[0].score == pytest.approx(1.0)


def test_empty_search_and_bad_top_k_return_nothing():
    store = _store()

    assert store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=0) == []
    assert store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=-2) == []


def test_dimension_mismatch_is_rejected():
    store = _store()

    with pytest.raises(ValueError, match="dimensions"):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32))


def test_save_and_load_round_trip(tmp_path):
    store = _store()

    store.save(tmp_path)
    loaded = VectorStore.load(tmp_path)

    assert loaded is not None
    assert len(loaded) == 2
    assert loaded.model_name == "fake-model"
    assert loaded.dimension == 2
    assert loaded.chunks == store.chunks
    assert loaded.chunks[0].section == "Methods"
    assert loaded.chunks[0].file_hash == "hash"
    assert loaded.paper_hashes == ["hash"]
    assert loaded.paper_meta == [{"file_hash": "hash", "title": "Paper"}]
    assert loaded.search(np.array([1.0, 0.0], dtype=np.float32))[0].chunk.text == "alpha passage"


def test_load_returns_none_when_no_files_exist(tmp_path):
    assert VectorStore.load(tmp_path) is None


def test_load_rejects_incomplete_index(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(IndexingError, match="incomplete"):
        VectorStore.load(tmp_path)


def test_clear_index_files_removes_saved_index(tmp_path):
    store = _store()
    store.save(tmp_path)

    clear_index_files(tmp_path)

    assert VectorStore.load(tmp_path) is None


def test_saving_an_empty_store_is_rejected():
    store = VectorStore(
        [],
        np.empty((0, 3), dtype=np.float32),
        model_name="fake-model",
    )

    with pytest.raises(IndexingError, match="no chunks"):
        store.save(Path("/tmp/researchmate-unused-index"))


def test_paper_hashes_are_unique_and_keep_library_order():
    chunks = [
        _chunk("alpha", 0),
        _chunk("beta", 1),
        _chunk("gamma", 2),
    ]
    chunks[0] = replace(chunks[0], paper_hash="one")
    chunks[1] = replace(chunks[1], paper_hash="two")
    chunks[2] = replace(chunks[2], paper_hash="one")
    store = VectorStore(
        chunks,
        np.ones((3, 2), dtype=np.float32),
        model_name="fake-model",
    )

    assert store.paper_hashes == ["one", "two"]
