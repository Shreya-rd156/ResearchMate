"""Tests for similarity retrieval, MMR, context building and the RAG pipeline."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from core.chunker import Chunk
from core.context import ContextBuilder
from core.exceptions import EmbeddingError, RetrievalError
from core.rag import RAGConfig, RAGPipeline
from core.retrieval import mmr_search, retrieve, similarity_search
from core.vector_store import VectorStore


def _chunk(
    text: str,
    index: int,
    *,
    paper: str = "paper.pdf",
    page: int = 1,
    section: str = "Methods",
    file_hash: str = "hash",
) -> Chunk:
    return Chunk(
        chunk_id=f"{file_hash}-p{page}-c{index}",
        paper_hash=file_hash,
        paper_name=paper,
        title="A Sample Paper",
        page_number=page,
        chunk_index=index,
        text=text,
        char_count=len(text),
        section=section,
    )


def _candidate_chunks() -> list[Chunk]:
    return [
        _chunk(
            "Alpha explains the retrieval method, the embedding model and the "
            "FAISS index in useful detail.",
            0,
            paper="alpha.pdf",
            page=1,
            section="Methods",
            file_hash="aaa",
        ),
        _chunk(
            "Beta repeats the retrieval method, the embedding model and the "
            "FAISS index almost word for word.",
            1,
            paper="beta.pdf",
            page=2,
            section="Results",
            file_hash="bbb",
        ),
        _chunk(
            "Gamma discusses limitations, evaluation results and future work "
            "for research assistants.",
            2,
            paper="gamma.pdf",
            page=3,
            section="Limitations",
            file_hash="ccc",
        ),
    ]


def _candidate_vectors() -> np.ndarray:
    return np.array(
        [
            [0.9, 0.4358899, 0.0],
            [0.89, 0.44, 0.1196],
            [0.45, 0.0, 0.8930],
        ],
        dtype=np.float32,
    )


def _store(include_low_quality: bool = False) -> VectorStore:
    chunks = _candidate_chunks()
    vectors = _candidate_vectors()
    if include_low_quality:
        chunks.append(
            _chunk(
                "....",
                3,
                paper="noise.pdf",
                page=4,
                section="References",
                file_hash="ddd",
            )
        )
        vectors = np.vstack([vectors, np.array([[1.0, 0.0, 0.0]], dtype=np.float32)])
    return VectorStore(
        chunks,
        vectors,
        model_name="fake-model",
        paper_meta=[{"file_hash": chunk.file_hash} for chunk in chunks],
    )


def _empty_store() -> VectorStore:
    return VectorStore(
        [],
        np.empty((0, 3), dtype=np.float32),
        model_name="fake-model",
    )


def _query() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0], dtype=np.float32)


def test_similarity_search_returns_ranked_chunks_with_metadata():
    results = similarity_search(
        _store(),
        _query(),
        top_k=2,
        similarity_threshold=0.4,
    )

    assert [result.paper_name for result in results] == ["alpha.pdf", "beta.pdf"]
    assert [result.rank for result in results] == [1, 2]
    assert results[0].similarity > results[1].similarity
    assert results[0].page_number == 1
    assert results[0].section == "Methods"
    assert results[0].file_hash == "aaa"
    assert results[0].chunk_id == "aaa-p1-c0"


def test_similarity_threshold_filters_weak_and_empty_results():
    assert [
        result.paper_name
        for result in similarity_search(
            _store(),
            _query(),
            top_k=3,
            similarity_threshold=0.5,
        )
    ] == ["alpha.pdf", "beta.pdf"]
    assert (
        similarity_search(
            _store(),
            _query(),
            top_k=3,
            similarity_threshold=0.95,
        )
        == []
    )


def test_mmr_prefers_a_diverse_second_result():
    plain = similarity_search(
        _store(),
        _query(),
        top_k=2,
        similarity_threshold=0.4,
    )
    diverse = mmr_search(
        _store(),
        _query(),
        top_k=2,
        similarity_threshold=0.4,
        lambda_mult=0.5,
        candidate_k=3,
    )

    assert [result.paper_name for result in plain] == ["alpha.pdf", "beta.pdf"]
    assert [result.paper_name for result in diverse] == ["alpha.pdf", "gamma.pdf"]
    assert diverse[1].mmr_score is not None


def test_mmr_candidate_pool_limits_diversity():
    small_pool = mmr_search(
        _store(),
        _query(),
        top_k=2,
        similarity_threshold=0.4,
        lambda_mult=0.5,
        candidate_k=2,
    )

    assert [result.paper_name for result in small_pool] == ["alpha.pdf", "beta.pdf"]


def test_low_quality_chunks_are_filtered():
    results = similarity_search(
        _store(include_low_quality=True),
        _query(),
        top_k=4,
        similarity_threshold=0.4,
    )

    assert "noise.pdf" not in {result.paper_name for result in results}
    assert [result.paper_name for result in results] == [
        "alpha.pdf",
        "beta.pdf",
        "gamma.pdf",
    ]


def test_retrieve_switches_between_similarity_and_mmr():
    similar = retrieve(
        _store(),
        _query(),
        top_k=2,
        similarity_threshold=0.4,
        use_mmr=False,
    )
    diverse = retrieve(
        _store(),
        _query(),
        top_k=2,
        similarity_threshold=0.4,
        use_mmr=True,
        lambda_mult=0.5,
        candidate_k=3,
    )

    assert [result.paper_name for result in similar] == ["alpha.pdf", "beta.pdf"]
    assert [result.paper_name for result in diverse] == ["alpha.pdf", "gamma.pdf"]


def test_empty_store_and_empty_results_are_safe():
    assert (
        similarity_search(
            _empty_store(),
            _query(),
            top_k=3,
            similarity_threshold=0.4,
        )
        == []
    )
    assert (
        mmr_search(
            _empty_store(),
            _query(),
            top_k=3,
            similarity_threshold=0.4,
            candidate_k=3,
        )
        == []
    )


@pytest.mark.parametrize(
    "top_k,threshold",
    [(0, 0.4), (-1, 0.4), (2, -0.1), (2, 1.1)],
)
def test_invalid_search_options_are_rejected(top_k, threshold):
    with pytest.raises(ValueError):
        similarity_search(
            _store(),
            _query(),
            top_k=top_k,
            similarity_threshold=threshold,
        )


def test_zero_query_vector_is_rejected():
    with pytest.raises(ValueError, match="zeros"):
        similarity_search(
            _store(),
            np.zeros(3, dtype=np.float32),
            top_k=2,
            similarity_threshold=0.4,
        )


def test_context_has_numbered_sources_and_preserves_metadata():
    results = similarity_search(
        _store(),
        _query(),
        top_k=3,
        similarity_threshold=0.4,
    )

    context = ContextBuilder(max_chars=2000, max_tokens=500).build(results)

    assert len(context.sources) == 3
    assert context.truncated is False
    assert context.char_count == len(context.text)
    assert context.estimated_tokens > 0
    assert "[1] alpha.pdf | page 1 | Methods" in context.text
    assert "Title: A Sample Paper" in context.text
    assert "Alpha explains the retrieval method" in context.text

    source = context.sources[0]
    assert source.citation_id == 1
    assert source.citation_label == "[1] alpha.pdf, p.1"
    assert source.chunk_id == "aaa-p1-c0"
    assert source.paper_name == "alpha.pdf"
    assert source.page_number == 1
    assert source.section == "Methods"
    assert source.file_hash == "aaa"
    payload = source.to_dict()
    assert payload["file_hash"] == "aaa"
    assert payload["snippet"].startswith("Alpha explains")


def test_context_budget_truncates_and_stops_at_the_limit():
    results = similarity_search(
        _store(),
        _query(),
        top_k=3,
        similarity_threshold=0.4,
    )

    context = ContextBuilder(max_chars=200).build(results)

    assert len(context.sources) == 1
    assert context.truncated is True
    assert context.char_count <= 200
    assert context.estimated_tokens <= 50
    assert context.text == context.text.strip()


def test_context_token_budget_is_enforced():
    results = similarity_search(
        _store(),
        _query(),
        top_k=3,
        similarity_threshold=0.4,
    )

    context = ContextBuilder(max_chars=1000, max_tokens=40).build(results)

    assert context.estimated_tokens <= 40
    assert context.truncated is True


def test_context_with_no_results_is_empty():
    context = ContextBuilder(max_chars=500).build([])

    assert context.text == ""
    assert context.sources == ()
    assert context.char_count == 0
    assert context.estimated_tokens == 0
    assert context.truncated is False
    assert context.is_empty is True


def test_invalid_context_budget_is_rejected():
    with pytest.raises(ValueError, match="max_chars"):
        ContextBuilder(max_chars=0)
    with pytest.raises(ValueError, match="max_tokens"):
        ContextBuilder(max_chars=500, max_tokens=0)


def _pipeline(*, use_mmr: bool = True, embed=None) -> RAGPipeline:
    config = RAGConfig(
        top_k=2,
        similarity_threshold=0.4,
        use_mmr=use_mmr,
        mmr_lambda=0.5,
        mmr_candidate_k=3,
        max_context_chars=2000,
    )

    def default_embed(texts, model_name):
        assert model_name == "fake-model"
        assert texts == ["What is the method?"]
        return _query().reshape(1, -1)

    return RAGPipeline(
        _store(),
        model_name="fake-model",
        config=config,
        embed=embed or default_embed,
    )


def test_pipeline_prepares_citation_ready_context_with_mmr():
    context = _pipeline().prepare("What is the method?")

    assert [source.paper_name for source in context.sources] == [
        "alpha.pdf",
        "gamma.pdf",
    ]
    assert context.sources[0].page_number == 1
    assert context.sources[1].page_number == 3
    assert "[1]" in context.text and "[2]" in context.text


def test_pipeline_can_use_plain_similarity():
    context = _pipeline(use_mmr=False).prepare("What is the method?")

    assert [source.paper_name for source in context.sources] == [
        "alpha.pdf",
        "beta.pdf",
    ]


def test_pipeline_empty_results_return_empty_context():
    config = RAGConfig(top_k=2, similarity_threshold=0.95)

    def embed(texts, model_name):
        return _query().reshape(1, -1)

    pipeline = RAGPipeline(
        _store(),
        model_name="fake-model",
        config=config,
        embed=embed,
    )

    context = pipeline.prepare("What is the method?")

    assert context.is_empty is True
    assert context.text == ""


def test_pipeline_rejects_blank_questions_and_missing_index():
    with pytest.raises(RetrievalError, match="question"):
        _pipeline().prepare("   ")
    with pytest.raises(RetrievalError, match="index"):
        RAGPipeline(
            None,
            model_name="fake-model",
            config=RAGConfig(),
            embed=lambda texts, model_name: _query().reshape(1, -1),
        ).prepare("What is the method?")


def test_pipeline_wraps_embedding_failure():
    def broken_embed(texts, model_name):
        raise RuntimeError("model exploded")

    with pytest.raises(RetrievalError, match="could not be embedded"):
        _pipeline(embed=broken_embed).prepare("What is the method?")


def test_pipeline_wraps_known_embedding_error():
    def known_embed(texts, model_name):
        raise EmbeddingError("model unavailable")

    with pytest.raises(RetrievalError, match="could not be embedded"):
        _pipeline(embed=known_embed).prepare("What is the method?")


def test_pipeline_wraps_dimension_mismatch():
    def wrong_shape(texts, model_name):
        return np.ones((1, 2), dtype=np.float32)

    with pytest.raises(RetrievalError, match="matched to the search index"):
        _pipeline(embed=wrong_shape).prepare("What is the method?")


def test_pipeline_wraps_unexpected_query_vector_shape():
    def bad_shape(texts, model_name):
        return np.array([1.0, 0.0], dtype=np.float32)

    with pytest.raises(RetrievalError, match="unexpected question vector"):
        _pipeline(embed=bad_shape).prepare("What is the method?")


def test_rag_config_validates_and_reads_settings():
    settings = SimpleNamespace(
        top_k=7,
        similarity_threshold=0.25,
        mmr_lambda=0.4,
        mmr_candidate_k=30,
        max_context_chars=9000,
    )
    config = RAGConfig.from_settings(settings)

    assert config.top_k == 7
    assert config.similarity_threshold == 0.25
    assert config.use_mmr is True
    assert config.mmr_lambda == 0.4
    assert config.mmr_candidate_k == 30
    assert config.max_context_chars == 9000

    with pytest.raises(ValueError, match="top_k"):
        RAGConfig(top_k=0)
    with pytest.raises(ValueError, match="similarity_threshold"):
        RAGConfig(similarity_threshold=2.0)
    with pytest.raises(ValueError, match="mmr_lambda"):
        RAGConfig(mmr_lambda=-0.1)
    with pytest.raises(ValueError, match="mmr_candidate_k"):
        RAGConfig(mmr_candidate_k=0)
