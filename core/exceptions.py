"""Errors that the UI can show as a friendly message instead of a traceback."""

from __future__ import annotations


class ResearchMateError(Exception):
    """Base class for every expected ResearchMate failure."""


class PDFError(ResearchMateError):
    """Base class for problems with an uploaded PDF."""


class PDFValidationError(PDFError):
    """The file cannot be accepted (wrong type, too large, encrypted, scanned)."""


class PDFExtractionError(PDFError):
    """The PDF opened, but one of its pages could not be read."""


class UnsupportedFileTypeError(PDFValidationError):
    """The file is not a PDF, even if its name ends in .pdf."""


class PDFTooLargeError(PDFValidationError):
    """The file is bigger than MAX_UPLOAD_MB."""


class EncryptedPDFError(PDFValidationError):
    """The PDF needs a password before its text can be read."""


class EmptyPDFError(PDFValidationError):
    """The PDF contains no pages."""


class CorruptPDFError(PDFValidationError):
    """The PDF structure is damaged, so PyMuPDF cannot open it."""


class ScannedPDFError(PDFValidationError):
    """There is not enough selectable text, which usually means a scan."""


class IndexingError(ResearchMateError):
    """Text was extracted, but it could not be turned into a searchable index."""


class EmbeddingError(IndexingError):
    """The embedding model could not load or could not encode the chunks."""


class RetrievalError(ResearchMateError):
    """A question could not be turned into ranked, citation-ready passages."""
