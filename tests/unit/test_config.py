import os

import pytest

from src.config.models import (
    DEMO_MODEL,
    ModelConfigError,
    build_model,
    describe_error,
    missing_key,
    model_choices,
)
from src.config.settings import Settings, configure_tracing

FAKE_KEY = "fake-key-for-tests-only"


@pytest.mark.parametrize(
    "name, variable",
    [
        ("deepseek:deepseek-flash", "DEEPSEEK_API_KEY"),
        ("openai:some-model", "OPENAI_API_KEY"),
    ],
)
def test_missing_key_is_named(settings, monkeypatch, name, variable):
    assert missing_key(name, settings) == variable
    with pytest.raises(ModelConfigError, match=variable):
        build_model(name, settings)
    monkeypatch.setenv(variable, FAKE_KEY)
    assert missing_key(name, Settings()) is None
    assert build_model(name, Settings())


@pytest.mark.parametrize("name", ["no-provider", "deepseek:", "unknown:model"])
def test_bad_model_names_are_explained(settings, name):
    with pytest.raises(ModelConfigError):
        missing_key(name, settings)


def test_demo_model_needs_no_key(settings):
    assert missing_key(DEMO_MODEL, settings) is None


def test_empty_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    assert Settings().deepseek_api_key is None


def test_settings_never_print_a_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY)
    settings = Settings()
    assert FAKE_KEY not in repr(settings) + str(settings) + settings.model_dump_json()
    assert settings.secret_values() == [FAKE_KEY]


def test_error_text_never_repeats_the_provider_message():
    class ProviderError(Exception):
        status_code = 401

    text = describe_error(ProviderError(f"bad key {FAKE_KEY}"))
    assert "rejected the API key" in text
    assert FAKE_KEY not in text
    assert FAKE_KEY not in describe_error(RuntimeError(FAKE_KEY))


def test_tracing_is_off_even_if_the_shell_has_it_on(settings, monkeypatch):
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(name, "true")
    configure_tracing(settings)
    assert os.environ["LANGSMITH_TRACING"] == "false"
    assert "LANGCHAIN_TRACING_V2" not in os.environ


def request_for(monkeypatch, **options):
    monkeypatch.setenv("DEEPSEEK_API_KEY", FAKE_KEY)
    return build_model("deepseek:deepseek-flash", Settings(), **options)._get_request_payload("hello")


def test_deepseek_requests_use_its_own_parameter_names(monkeypatch):
    body = request_for(monkeypatch)["extra_body"]
    assert body == {"max_tokens": 16_000, "reasoning_effort": "low"}
    helper = request_for(monkeypatch, thinking="none")["extra_body"]
    assert helper["thinking"] == {"type": "disabled"} and "reasoning_effort" not in helper


def test_the_picker_offers_both_deepseek_models(settings):
    assert model_choices(settings) == [DEMO_MODEL, "deepseek:deepseek-flash", "deepseek:deepseek-v4-pro"]
