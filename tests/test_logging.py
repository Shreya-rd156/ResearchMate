"""Checks that logs are written once and never keep the API key."""

from config import reset_settings
from utils.logger import setup_logging


def test_log_file_redacts_the_api_key(tmp_path, monkeypatch):
    secret = "super-secret-key"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    reset_settings()

    log_path = tmp_path / "app.log"
    logger = setup_logging(log_path)
    logger.info("calling the model with key %s", secret)

    text = log_path.read_text(encoding="utf-8")
    assert secret not in text
    assert "[REDACTED]" in text
    assert "researchmate" in text


def test_setup_logging_does_not_duplicate_lines(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_settings()

    log_path = tmp_path / "app.log"
    setup_logging(log_path)
    logger = setup_logging(log_path)
    logger.info("hello from researchmate")

    matches = [line for line in log_path.read_text(encoding="utf-8").splitlines() if "hello from researchmate" in line]
    assert len(matches) == 1
