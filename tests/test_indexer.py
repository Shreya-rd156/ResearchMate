"""Tests for one-paper indexing, merging, manifest fields and save errors."""

from __future__ import annotations

import numpy as np
import pytest

from core.exceptions import EmbeddingError, IndexingError
from core.indexer import (
    PaperVectors,
    build_vector_store,
    index_paper,
    paper_manifest_entry,
    save_vector_store,
)


def _paper(pages: list[str], file_hash: str = "a" * 64) -> dict:
    return {
        "file_hash": file_hash,
        "file_name": "sample.pdf",
        "paper_name": "sample.pdf",
        "title": "Sample Paper",
        "page_count": len(pages),
        "word_count": 12,
        "char_count": 80,
        "pages_with_text": len(pages),
        "file_size": 1234,
        "pages": [
            {"page_number": index + 1, "text": text}
            for index, text in enumerate(pages)
        ],
    }


def _fake_embed(texts: list[str], model_name: str) -> np.ndarray:
    assert model_name == "fake-model"
    return np.array(
        [[float(len(text)), 1.0] for text in texts],
        dtype=np.float32,
    )


def test_index_paper_chunks_and_embeds_every_chunk():
    paper = _paper(
        [
            "A short page about retrieval augmented generation.",
            "Another page about embeddings and vector search.",
        ]
    )

    bundle = index_paper(
        paper,
        chunk_size=900,
        chunk_overlap=150,
        model_name="fake-model",
        embed=_fake_embed,
    )

    assert bundle.chunk_count == 2
    assert len(bundle.chunks) == 2
    assert bundle.vectors.shape == (2, 2)
    assert bundle.vectors.dtype == np.float32
    assert bundle.model_name == "fake-model"
    assert [chunk.page_number for chunk in bundle.chunks] == [1, 2]


def test_paper_without_usable_text_is_rejected():
    paper = _paper([])

    with pytest.raises(IndexingError, match="enough readable text"):
        index_paper(
            paper,
            chunk_size=900,
            chunk_overlap=150,
            model_name="fake-model",
            embed=_fake_embed,
        )


def test_bad_embedding_shape_is_rejected():
    paper = _paper(["A short page about retrieval."])

    def bad_embed(texts, model_name):
        return np.array([1.0, 2.0], dtype=np.float32)

    with pytest.raises(EmbeddingError, match="unexpected vector shape"):
        index_paper(
            paper,
            chunk_size=900,
            chunk_overlap=150,
            model_name="fake-model",
            embed=bad_embed,
        )


def test_unexpected_embedding_failure_is_wrapped():
    paper = _paper(["A short page about retrieval."])

    def broken_embed(texts, model_name):
        raise RuntimeError("boom")

    with pytest.raises(IndexingError, match="embedding step failed"):
        index_paper(
            paper,
            chunk_size=900,
            chunk_overlap=150,
            model_name="fake-model",
            embed=broken_embed,
        )


def test_build_vector_store_merges_papers_in_order():
    first = PaperVectors(
        chunks=(
            _chunk("first paper", "one", 1, 0),
        ),
        vectors=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="fake-model",
    )
    second = PaperVectors(
        chunks=(
            _chunk("second paper", "two", 1, 0),
        ),
        vectors=np.array([[0.0, 1.0]], dtype=np.float32),
        model_name="fake-model",
    )

    store = build_vector_store(
        {"one": first, "two": second},
        paper_meta=[{"file_hash": "one"}, {"file_hash": "two"}],
    )

    assert len(store) == 2
    assert store.paper_hashes == ["one", "two"]
    assert store.search(np.array([0.0, 1.0], dtype=np.float32))[0].chunk.text == "second paper"


def test_build_vector_store_rejects_empty_input():
    with pytest.raises(IndexingError, match="no indexed papers"):
        build_vector_store({})


def test_build_vector_store_rejects_mixed_models():
    first = PaperVectors(
        chunks=(_chunk("first", "one", 1, 0),),
        vectors=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="model-a",
    )
    second = PaperVectors(
        chunks=(_chunk("second", "two", 1, 0),),
        vectors=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="model-b",
    )

    with pytest.raises(IndexingError, match="different embedding models"):
        build_vector_store({"one": first, "two": second})


def test_manifest_entry_keeps_only_small_fields():
    entry = paper_manifest_entry(_paper(["A short page about retrieval."]), 3)

    assert entry["file_hash"] == "a" * 64
    assert entry["title"] == "Sample Paper"
    assert entry["chunk_count"] == 3
    assert "pages" not in entry
    assert "full_text" not in entry


def test_save_vector_store_wraps_filesystem_errors(tmp_path):
    first = PaperVectors(
        chunks=(_chunk("first", "one", 1, 0),),
        vectors=np.array([[1.0, 0.0]], dtype=np.float32),
        model_name="fake-model",
    )
    store = build_vector_store({"one": first})
    not_a_folder = tmp_path / "not-a-folder"
    not_a_folder.write_text("file", encoding="utf-8")

    with pytest.raises(IndexingError, match="could not be saved"):
        save_vector_store(store, not_a_folder)


def _chunk(text: str, paper_hash: str, page: int, index: int):
    from core.chunker import Chunk

    return Chunk(
        chunk_id=f"{paper_hash}-p{page}-c{index}",
        paper_hash=paper_hash,
        paper_name=f"{paper_hash}.pdf",
        title=paper_hash,
        page_number=page,
        chunk_index=index,
        text=text,
        char_count=len(text),
    )
