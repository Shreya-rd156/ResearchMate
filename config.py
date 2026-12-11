"""Load ResearchMate settings from the environment exactly once.

A `.env` file is a private text file of NAME=value lines that stays on your
computer. `python-dotenv` reads it when this module is first imported.
Model names are read from the environment so you can switch models by
editing `.env`, without changing Python code.

The Gemini API key is stored on the settings object and is never included
in `repr(settings)` or in log files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Folder that contains this file. All data and log paths hang off it.
PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"

# Read .env once. override=False means a variable already set in the shell wins.
load_dotenv(ENV_PATH, override=False)

_ALLOWED_PROVIDERS = {"gemini", "ollama"}
_ALLOWED_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

# Used only when the matching variable is missing or blank.
_DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_DEFAULT_OLLAMA_MODEL = "llama3.2"
_DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _text(name: str, default: str) -> str:
    """Return a stripped environment variable, or `default` when it is blank."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip()


def _int(name: str, default: int) -> int:
    """Read an integer setting. Raise a clear error if the value is not a number."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a whole number. Got {raw!r}.") from exc


def _float(name: str, default: float) -> float:
    """Read a decimal setting. Raise a clear error if the value is not a number."""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number. Got {raw!r}.") from exc


@dataclass(frozen=True)
class Settings:
    """Every knob the app needs, gathered in one place.

    `frozen=True` means code cannot accidentally change a setting after load.
    Change values in `.env` instead.
    """

    llm_provider: str
    gemini_api_key: str
    gemini_model: str
    ollama_model: str
    ollama_base_url: str
    embedding_model: str
    top_k: int
    temperature: float
    similarity_threshold: float
    mmr_lambda: float
    mmr_candidate_k: int
    chunk_size: int
    chunk_overlap: int
    max_history_turns: int
    max_upload_mb: int
    max_context_chars: int
    log_level: str
    project_root: Path
    data_dir: Path
    samples_dir: Path
    index_dir: Path
    chat_db_path: Path
    log_dir: Path
    log_file: Path

    @property
    def active_model(self) -> str:
        """The model name for the provider selected in `.env`."""
        if self.llm_provider == "ollama":
            return self.ollama_model
        return self.gemini_model

    @property
    def gemini_key_configured(self) -> bool:
        """True when a Gemini key is present. Does not reveal the key."""
        return bool(self.gemini_api_key)

    def __repr__(self) -> str:
        key_state = "set" if self.gemini_api_key else "missing"
        return (
            "Settings("
            f"provider={self.llm_provider!r}, "
            f"model={self.active_model!r}, "
            f"embedding_model={self.embedding_model!r}, "
            f"gemini_api_key={key_state})"
        )


def _load_settings() -> Settings:
    """Read the environment and check that the numbers make sense."""
    provider = _text("LLM_PROVIDER", "gemini").lower()
    if provider not in _ALLOWED_PROVIDERS:
        raise ValueError(
            "LLM_PROVIDER must be 'gemini' or 'ollama'. "
            f"Got {provider!r}. Edit .env and try again."
        )

    log_level = _text("LOG_LEVEL", "INFO").upper()
    if log_level not in _ALLOWED_LOG_LEVELS:
        allowed = ", ".join(sorted(_ALLOWED_LOG_LEVELS))
        raise ValueError(f"LOG_LEVEL must be one of {allowed}. Got {log_level!r}.")

    top_k = _int("TOP_K", 5)
    temperature = _float("TEMPERATURE", 0.2)
    similarity_threshold = _float("SIMILARITY_THRESHOLD", 0.35)
    mmr_lambda = _float("MMR_LAMBDA", 0.6)
    mmr_candidate_k = _int("MMR_CANDIDATE_K", 20)
    chunk_size = _int("CHUNK_SIZE", 900)
    chunk_overlap = _int("CHUNK_OVERLAP", 150)
    max_history_turns = _int("MAX_HISTORY_TURNS", 5)
    max_upload_mb = _int("MAX_UPLOAD_MB", 20)
    max_context_chars = _int("MAX_CONTEXT_CHARS", 12000)

    if top_k < 1:
        raise ValueError("TOP_K must be at least 1.")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("TEMPERATURE must be between 0 and 2.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("SIMILARITY_THRESHOLD must be between 0 and 1.")
    if not 0.0 <= mmr_lambda <= 1.0:
        raise ValueError("MMR_LAMBDA must be between 0 and 1.")
    if mmr_candidate_k < 1:
        raise ValueError("MMR_CANDIDATE_K must be at least 1.")
    if chunk_size < 200:
        raise ValueError("CHUNK_SIZE must be at least 200 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be zero or more, and smaller than CHUNK_SIZE.")
    if max_history_turns < 1:
        raise ValueError("MAX_HISTORY_TURNS must be at least 1.")
    if max_upload_mb < 1:
        raise ValueError("MAX_UPLOAD_MB must be at least 1.")
    if max_context_chars < 500:
        raise ValueError("MAX_CONTEXT_CHARS must be at least 500.")

    data_dir = PROJECT_ROOT / "data"
    log_dir = PROJECT_ROOT / "logs"
    return Settings(
        llm_provider=provider,
        gemini_api_key=_text("GEMINI_API_KEY", ""),
        gemini_model=_text("GEMINI_MODEL", _DEFAULT_GEMINI_MODEL),
        ollama_model=_text("OLLAMA_MODEL", _DEFAULT_OLLAMA_MODEL),
        ollama_base_url=_text("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        embedding_model=_text("EMBEDDING_MODEL", _DEFAULT_EMBEDDING_MODEL),
        top_k=top_k,
        temperature=temperature,
        similarity_threshold=similarity_threshold,
        mmr_lambda=mmr_lambda,
        mmr_candidate_k=mmr_candidate_k,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_history_turns=max_history_turns,
        max_upload_mb=max_upload_mb,
        max_context_chars=max_context_chars,
        log_level=log_level,
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        samples_dir=data_dir / "samples",
        index_dir=data_dir / "index",
        chat_db_path=data_dir / "chats.db",
        log_dir=log_dir,
        log_file=log_dir / "app.log",
    )


_cached: Settings | None = None


def get_settings() -> Settings:
    """Return settings, building them on the first call and reusing them after that."""
    global _cached
    if _cached is None:
        _cached = _load_settings()
    return _cached


def reset_settings() -> None:
    """Drop the cached settings so the next call reads the environment again.

    Tests use this after changing environment variables. The app itself
    should keep using get_settings().
    """
    global _cached
    _cached = None
