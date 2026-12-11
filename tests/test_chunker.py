"""Tests for page-safe chunking and citation metadata."""

from __future__ import annotations

import pytest

from core.chunker import chunk_paper


def _paper(pages: list[tuple[int, str]], file_hash: str = "a" * 64) -> dict:
    return {
        "file_hash": file_hash,
        "paper_name": "sample.pdf",
        "title": "A Sample Paper",
        "pages": [
            {"page_number": page_number, "text": text}
            for page_number, text in pages
        ],
    }


def _sentences(marker: str, count: int) -> str:
    return " ".join(
        f"{marker} sentence number {index} explains the method clearly."
        for index in range(count)
    )


def _overlap_length(left: str, right: str) -> int:
    for size in range(min(len(left), len(right)), 0, -1):
        if left[-size:] == right[:size]:
            return size
    return 0


def test_short_page_becomes_one_chunk_with_citation_metadata():
    paper = _paper([(1, "A short abstract about retrieval augmented generation.")])

    chunks = chunk_paper(paper, chunk_size=900, chunk_overlap=150)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.paper_hash == paper["file_hash"]
    assert chunk.paper_name == "sample.pdf"
    assert chunk.title == "A Sample Paper"
    assert chunk.page_number == 1
    assert chunk.chunk_index == 0
    assert chunk.chunk_id == "aaaaaaaaaaaa-p1-c0"
    assert chunk.text == "A short abstract about retrieval augmented generation."
    assert chunk.char_count == len(chunk.text)


def test_long_pages_are_split_per_page_with_overlap():
    paper = _paper(
        [
            (1, _sentences("ALPHA", 60)),
            (2, _sentences("BETA", 60)),
        ]
    )

    chunks = chunk_paper(paper, chunk_size=400, chunk_overlap=100)

    assert len(chunks) > 4
    assert {chunk.page_number for chunk in chunks} == {1, 2}
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(chunk.text) <= 425 for chunk in chunks)
    assert all(chunk.char_count == len(chunk.text) for chunk in chunks)
    assert all("ALPHA" in chunk.text for chunk in chunks if chunk.page_number == 1)
    assert all("BETA" in chunk.text for chunk in chunks if chunk.page_number == 2)

    pairs = [
        (left, right)
        for left, right in zip(chunks, chunks[1:])
        if left.page_number == right.page_number
    ]
    assert pairs
    assert max(_overlap_length(left.text, right.text) for left, right in pairs) >= 20
    assert chunks[0].text.rstrip().endswith((".", "!", "?"))


def test_chunking_is_deterministic_and_ids_are_unique():
    paper = _paper([(1, _sentences("GAMMA", 40))])

    first = chunk_paper(paper, chunk_size=350, chunk_overlap=80)
    second = chunk_paper(paper, chunk_size=350, chunk_overlap=80)

    assert first == second
    assert len({chunk.chunk_id for chunk in first}) == len(first)


def test_short_pages_are_skipped_without_losing_other_pages():
    paper = _paper([(1, "Hi"), (2, _sentences("DELTA", 5))])

    chunks = chunk_paper(paper, chunk_size=900, chunk_overlap=150)

    assert chunks
    assert all(chunk.page_number == 2 for chunk in chunks)


def test_missing_hash_is_rejected():
    paper = _paper([(1, "Some readable text for the paper.")], file_hash="")

    with pytest.raises(ValueError, match="file_hash"):
        chunk_paper(paper)


def test_overlap_must_be_smaller_than_chunk_size():
    paper = _paper([(1, _sentences("EPSILON", 5))])

    with pytest.raises(ValueError, match="overlap"):
        chunk_paper(paper, chunk_size=300, chunk_overlap=300)


def test_page_numbers_fall_back_to_position():
    paper = {
        "file_hash": "b" * 64,
        "paper_name": "fallback.pdf",
        "title": "Fallback",
        "pages": [{"text": "Readable text without an explicit page number."}],
    }

    chunks = chunk_paper(paper)

    assert chunks[0].page_number == 1
