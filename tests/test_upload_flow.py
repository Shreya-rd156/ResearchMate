"""Tests for turning uploaded files into library paper dictionaries."""

from __future__ import annotations

import pymupdf

from ui.uploads import ingest_files


class FakeUpload:
    """The part of Streamlit's UploadedFile that ingest_files uses."""

    def __init__(self, name: str, data: bytes, file_id: str) -> None:
        self.name = name
        self.file_id = file_id
        self.size = len(data)
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _pdf_bytes(pages: list[str], *, title: str | None = None) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 760), text * 8, fontsize=11)
    if title is not None:
        document.set_metadata({"title": title})
    data = document.tobytes()
    document.close()
    return data


def test_valid_upload_adds_one_paper_and_is_processed_once():
    data = _pdf_bytes(["First page about transformers. "], title="Transformer Study")
    upload = FakeUpload("transformer.pdf", data, "file-1")
    papers: list[dict] = []
    processed: dict[str, str] = {}

    notices = ingest_files(
        [upload],
        papers=papers,
        processed=processed,
        max_upload_mb=20,
    )

    assert len(notices) == 1
    assert notices[0][0] == "success"
    assert "Transformer Study" in notices[0][1]
    assert len(papers) == 1
    assert papers[0]["title"] == "Transformer Study"
    assert papers[0]["page_count"] == 1
    assert papers[0]["pages"][0]["page_number"] == 1
    assert papers[0]["full_text"]
    assert processed["file-1"] == papers[0]["file_hash"]
    assert "chunk_count" not in papers[0]

    assert (
        ingest_files([upload], papers=papers, processed=processed, max_upload_mb=20)
        == []
    )
    assert len(papers) == 1


def test_same_bytes_under_a_new_file_id_is_reported_as_duplicate():
    data = _pdf_bytes(["First page about retrieval. "], title="Retrieval Study")
    papers: list[dict] = []
    processed: dict[str, str] = {}

    ingest_files(
        [FakeUpload("retrieval.pdf", data, "file-1")],
        papers=papers,
        processed=processed,
        max_upload_mb=20,
    )
    notices = ingest_files(
        [FakeUpload("retrieval-copy.pdf", data, "file-2")],
        papers=papers,
        processed=processed,
        max_upload_mb=20,
    )

    assert notices[0][0] == "info"
    assert "already in your library" in notices[0][1]
    assert len(papers) == 1
    assert processed["file-2"] == papers[0]["file_hash"]


def test_invalid_upload_returns_an_error_and_adds_nothing():
    papers: list[dict] = []
    processed: dict[str, str] = {}
    notices = ingest_files(
        [FakeUpload("notes.pdf", b"this is not a pdf", "file-1")],
        papers=papers,
        processed=processed,
        max_upload_mb=20,
    )

    assert notices[0][0] == "error"
    assert "valid PDF" in notices[0][1]
    assert papers == []
    assert processed["file-1"] == "error"


def test_two_valid_files_are_both_added_in_order():
    first = _pdf_bytes(["First paper about attention. "], title="Attention Study")
    second = _pdf_bytes(["Second paper about BERT. "], title="BERT Study")
    papers: list[dict] = []
    processed: dict[str, str] = {}

    notices = ingest_files(
        [
            FakeUpload("attention.pdf", first, "file-1"),
            FakeUpload("bert.pdf", second, "file-2"),
        ],
        papers=papers,
        processed=processed,
        max_upload_mb=20,
    )

    assert [level for level, _ in notices] == ["success", "success"]
    assert [paper["title"] for paper in papers] == ["Attention Study", "BERT Study"]
    assert set(processed) == {"file-1", "file-2"}
