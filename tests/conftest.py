"""Tests never read the real .env or the shell's keys, and never call a provider."""

import pytest

from src.config.settings import Settings

KEY_VARIABLES = ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "LANGSMITH_API_KEY"]


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    for name in [*KEY_VARIABLES, "LANGSMITH_TRACING"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture
def settings():
    return Settings()
