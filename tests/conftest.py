"""Tests never read the real .env or the shell's keys, and never call a provider."""

import pytest

from src.config.settings import Settings
from src.rag.models import LocalModels

KEY_VARIABLES = ["OPENAI_API_KEY", "DEEPSEEK_API_KEY", "TAVILY_API_KEY", "LANGSMITH_API_KEY"]


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    for name in [*KEY_VARIABLES, "LANGSMITH_TRACING"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture(autouse=True)
def no_real_local_models(monkeypatch, tmp_path):
    """Point at an empty folder, and fail loudly if anything tries to download."""

    def refuse(*args):
        raise AssertionError("a test tried to download a model")

    monkeypatch.setenv("CONTEXTLAB_MODEL_FOLDER", str(tmp_path / "models"))
    monkeypatch.setattr(LocalModels, "download", refuse)


@pytest.fixture
def settings():
    return Settings()
