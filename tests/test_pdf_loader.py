"""Tests for PDF validation, page extraction, title detection and cleaning."""

from __future__ import annotations

import pymupdf
import pytest

from core.exceptions import (
    CorruptPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFTooLargeError,
    ScannedPDFError,
    UnsupportedFileTypeError,
)
from core.pdf_loader import clean_text, extract_pdf, validate_pdf_bytes


def _pdf_bytes(pages: list[str], *, title: str | None = None) -> bytes:
    """Build a small text-based PDF entirely in memory."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 540, 760), text, fontsize=11)
    if title is not None:
        document.set_metadata({"title": title})
    data = document.tobytes()
    document.close()
    return data


def _sample_text(phrase: str) -> str:
    return (phrase + " ") * 8


def test_extracts_each_page_with_one_based_numbers():
    data = _pdf_bytes(
        [
            _sample_text("Alpha page about transformers."),
            _sample_text("Beta page about retrieval."),
        ]
    )

    paper = extract_pdf(data, file_name="paper.pdf", max_upload_mb=20)

    assert paper.page_count == 2
    assert [page.page_number for page in paper.pages] == [1, 2]
    assert "Alpha page" in paper.pages[0].text
    assert "Beta page" in paper.pages[1].text
    assert "transformers" in paper.full_text
    assert paper.word_count > 20
    assert paper.char_count == len(paper.full_text)
    assert paper.pages_with_text == 2
    assert len(paper.file_hash) == 64
    assert paper.file_size == len(data)


def test_uses_pdf_metadata_title():
    data = _pdf_bytes(
        [_sample_text("Body text about methods.")],
        title="Metadata Research Title",
    )
    paper = extract_pdf(data, file_name="paper.pdf", max_upload_mb=20)
    assert paper.title == "Metadata Research Title"


def test_falls_back_to_the_largest_font_on_page_one():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 80), "A Study of Test Extraction", fontsize=22)
    page.insert_textbox(
        pymupdf.Rect(72, 110, 540, 700),
        _sample_text("Body text about results."),
        fontsize=11,
    )
    data = document.tobytes()
    document.close()

    paper = extract_pdf(data, file_name="paper.pdf", max_upload_mb=20)
    assert paper.title == "A Study of Test Extraction"


def test_cleans_ligatures_whitespace_and_line_breaks():
    raw = "infor-\nmation \ufb01le\r\n\r\n\r\nnext\tstep   here"
    assert clean_text(raw) == "information file\n\nnext step here"
    assert clean_text("state-\nof-the-art") == "state-of-the-art"
    assert clean_text("soft\u00adhyphen") == "softhyphen"
    assert clean_text("zero\u200bwidth\u3000space") == "zerowidth space"
    assert clean_text("") == ""


def test_rejects_scanned_pdf_with_no_text_layer():
    data = _pdf_bytes([""])
    with pytest.raises(ScannedPDFError, match="selectable text"):
        extract_pdf(data, file_name="scan.pdf", max_upload_mb=20)


def test_rejects_encrypted_pdf(tmp_path):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(
        pymupdf.Rect(72, 72, 540, 760),
        _sample_text("Secret text about methods."),
        fontsize=11,
    )
    path = tmp_path / "secret.pdf"
    document.save(
        path,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="secret",
    )
    document.close()

    with pytest.raises(EncryptedPDFError, match="password"):
        extract_pdf(path.read_bytes(), file_name="secret.pdf", max_upload_mb=20)


def test_rejects_content_that_is_not_a_pdf():
    with pytest.raises(UnsupportedFileTypeError, match="does not look like"):
        extract_pdf(b"hello, not a pdf", file_name="fake.pdf", max_upload_mb=20)


def test_rejects_wrong_extension():
    data = _pdf_bytes([_sample_text("Body text about methods.")])
    with pytest.raises(UnsupportedFileTypeError, match="not a PDF"):
        extract_pdf(data, file_name="paper.txt", max_upload_mb=20)


def test_rejects_oversized_file():
    data = _pdf_bytes([_sample_text("Body text about methods.")])
    oversized = data + b"\0" * (1024 * 1024 + 10)
    with pytest.raises(PDFTooLargeError, match="limit is 1 MB"):
        extract_pdf(oversized, file_name="big.pdf", max_upload_mb=1)


def test_rejects_corrupt_pdf():
    with pytest.raises(CorruptPDFError, match="damaged"):
        extract_pdf(b"%PDF-1.7\nbroken", file_name="broken.pdf", max_upload_mb=20)


def test_rejects_pdf_with_zero_pages():
    blob = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
    with pytest.raises(EmptyPDFError, match="no pages"):
        extract_pdf(blob, file_name="empty.pdf", max_upload_mb=20)


def test_hash_is_deterministic():
    data = _pdf_bytes([_sample_text("Body text about methods.")])
    first = extract_pdf(data, file_name="paper.pdf", max_upload_mb=20)
    second = extract_pdf(data, file_name="renamed.pdf", max_upload_mb=20)
    assert first.file_hash == second.file_hash


def test_valid_file_passes_validation_without_raising():
    data = _pdf_bytes([_sample_text("Body text about methods.")])
    validate_pdf_bytes(data, file_name="paper.pdf", max_upload_mb=20)


def test_long_title_is_truncated():
    data = _pdf_bytes(
        [_sample_text("Body text about methods.")],
        title="A Very Long Research Title " * 20,
    )
    paper = extract_pdf(data, file_name="paper.pdf", max_upload_mb=20)
    assert len(paper.title) <= 180
    assert paper.title.endswith("...")


def test_error_message_strips_paths_and_control_characters():
    with pytest.raises(UnsupportedFileTypeError) as excinfo:
        extract_pdf(
            b"not a pdf",
            file_name="../../evil\nname.pdf",
            max_upload_mb=20,
        )

    message = str(excinfo.value)
    assert "evilname.pdf" in message
    assert ".." not in message
    assert "\n" not in message
