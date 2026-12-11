"""Write ResearchMate logs to the terminal and to logs/app.log.

A logger is Python's standard way to record what the program did. We use one
named "researchmate" so later phases can log retrieved chunks and scores
without printing stack traces in the Streamlit page.

Call setup_logging() once at startup. It is safe to call again: old handlers
are removed first, so lines are not written twice.
"""

from __future__ import annotations

import logging
from pathlib import Path

from config import get_settings


class _RedactApiKeyFilter(logging.Filter):
    """Swap the Gemini API key for [REDACTED] if it ever reaches a log line."""

    def filter(self, record: logging.LogRecord) -> bool:
        key = get_settings().gemini_api_key
        # Ignore empty or tiny values so we do not blank out ordinary words.
        if not key or len(key) < 8:
            return True
        message = record.getMessage()
        if key not in message:
            return True
        record.msg = message.replace(key, "[REDACTED]")
        record.args = ()
        return True


def setup_logging(log_file: Path | None = None) -> logging.Logger:
    """Attach a console handler and a file handler to the ResearchMate logger.

    Args:
        log_file: Where to write the log. Defaults to logs/app.log from settings.
            Tests pass a temporary path so they do not touch the real log.

    Returns:
        The configured logger. Use logger.info(...) / logger.exception(...).
    """
    settings = get_settings()
    path = log_file or settings.log_file
    path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("researchmate")
    logger.setLevel(settings.log_level)
    # Keep our lines out of the root logger, which would print them again.
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    redact = _RedactApiKeyFilter()

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    console.addFilter(redact)

    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redact)

    logger.addHandler(console)
    logger.addHandler(file_handler)
    return logger
