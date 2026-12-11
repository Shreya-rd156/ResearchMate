"""Checks that settings load from the environment and hide the API key."""

import config


def _clear_settings_env(monkeypatch) -> None:
    names = [
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "OLLAMA_MODEL",
        "OLLAMA_BASE_URL",
        "EMBEDDING_MODEL",
        "TOP_K",
        "TEMPERATURE",
        "SIMILARITY_THRESHOLD",
        "CHUNK_SIZE",
        "CHUNK_OVERLAP",
        "MAX_HISTORY_TURNS",
        "MAX_UPLOAD_MB",
        "MAX_CONTEXT_CHARS",
        "LOG_LEVEL",
    ]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    config.reset_settings()


def test_defaults_when_environment_is_empty(monkeypatch):
    _clear_settings_env(monkeypatch)
    settings = config.get_settings()

    assert settings.llm_provider == "gemini"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.active_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "all-MiniLM-L6-v2"
    assert settings.gemini_api_key == ""
    assert settings.gemini_key_configured is False
    assert settings.top_k == 5
    assert settings.chunk_size == 900
    assert settings.chunk_overlap == 150
    assert settings.log_file.name == "app.log"
    assert settings.chat_db_path.name == "chats.db"


def test_repr_hides_the_api_key(monkeypatch):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-key")
    config.reset_settings()

    settings = config.get_settings()
    text = repr(settings)

    assert settings.gemini_key_configured is True
    assert "super-secret-key" not in text
    assert "gemini_api_key=set" in text


def test_ollama_uses_its_own_model_name(monkeypatch):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5")
    config.reset_settings()

    settings = config.get_settings()
    assert settings.llm_provider == "ollama"
    assert settings.active_model == "qwen2.5"


def test_unknown_provider_is_rejected(monkeypatch):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    config.reset_settings()

    try:
        config.get_settings()
    except ValueError as exc:
        assert "LLM_PROVIDER" in str(exc)
    else:
        raise AssertionError("Expected an unknown provider to be rejected.")


def test_bad_number_is_rejected(monkeypatch):
    _clear_settings_env(monkeypatch)
    monkeypatch.setenv("TOP_K", "many")
    config.reset_settings()

    try:
        config.get_settings()
    except ValueError as exc:
        assert "TOP_K" in str(exc)
    else:
        raise AssertionError("Expected a bad TOP_K value to be rejected.")
