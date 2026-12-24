"""Turns a model name such as `deepseek:deepseek-flash` into a chat model.

Differences between providers belong here and nowhere else.
"""

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from src.config.settings import Settings

DEMO_MODEL = "demo:offline"
QUESTION_MARK = "\n\nQuestion: "  # separates the sources from the question in a request


class ModelConfigError(Exception):
    """A setup problem. The message is safe to show and never contains a key."""


@dataclass(frozen=True)
class ProviderProfile:
    key_env: str
    key_field: str
    base_url: str | None = None
    models: tuple[str, ...] = ()


PROVIDERS = {
    "deepseek": ProviderProfile(
        "DEEPSEEK_API_KEY",
        "deepseek_api_key",
        "https://api.deepseek.com",
        ("deepseek-flash", "deepseek-v4-pro"),
    ),
    "openai": ProviderProfile("OPENAI_API_KEY", "openai_api_key"),
}


def model_choices(settings: Settings) -> list[str]:
    """What the model picker offers: the demo, the configured model and its provider's others."""
    provider = settings.main_model.partition(":")[0]
    others = [f"{provider}:{name}" for name in PROVIDERS[provider].models] if provider in PROVIDERS else []
    return list(dict.fromkeys([DEMO_MODEL, settings.main_model, *others]))


def split_model_name(name: str) -> tuple[str, str]:
    provider, separator, model = name.partition(":")
    if not separator or not model:
        raise ModelConfigError(f"'{name}' is not a valid model name. Use provider:model.")
    return provider, model


def missing_key(name: str, settings: Settings) -> str | None:
    """The name of the environment variable still to be set, if any."""
    provider, _ = split_model_name(name)
    if provider == "demo":
        return None
    if provider not in PROVIDERS:
        raise ModelConfigError(f"Unknown provider '{provider}'. Use one of: {', '.join(PROVIDERS)}.")
    profile = PROVIDERS[provider]
    return None if getattr(settings, profile.key_field) else profile.key_env


def build_model(name: str, settings: Settings, *, thinking: str | None = None) -> BaseChatModel:
    """`thinking` overrides the setting. Small helper calls use "none", which is faster and cheaper."""
    provider, model = split_model_name(name)
    if provider == "demo":
        return DemoChatModel()
    if variable := missing_key(name, settings):
        raise ModelConfigError(f"{variable} is not set. Add it to the .env file, then try again.")
    from langchain_openai import ChatOpenAI

    profile = PROVIDERS[provider]
    options: dict[str, Any] = {}
    if provider == "deepseek":
        effort = thinking or settings.thinking
        options["extra_body"] = {
            # LangChain sends OpenAI's newer name for this limit, which DeepSeek does not document.
            "max_tokens": settings.max_output_tokens,
            **({"thinking": {"type": "disabled"}} if effort == "none" else {"reasoning_effort": effort}),
        }
    else:
        options["max_tokens"] = settings.max_output_tokens
    return ChatOpenAI(
        model=model,
        api_key=getattr(settings, profile.key_field),
        base_url=profile.base_url,
        timeout=settings.request_timeout_s,
        max_retries=0,  # we retry ourselves, so that every attempt is shown
        stream_usage=True,  # off by default when base_url is set
        **options,
    )


class DemoChatModel(BaseChatModel):
    """A scripted stand-in, so the app can be tried without an API key.

    It is not an AI and reports no token usage, so counts stay labelled as estimates.
    """

    delay_s: float = 0.04

    @property
    def _llm_type(self) -> str:
        return "contextlab-demo"

    @staticmethod
    def _reply(messages: list[BaseMessage]) -> str:
        questions = [message.text for message in messages if isinstance(message, HumanMessage)]
        evidence, _, question = questions[-1].rpartition(QUESTION_MARK)
        found = ""
        if sources := re.findall(r'<source id="(S\d+)"[^>]*>\s*(.*?)\s*</source>', evidence, re.S):
            quote = " ".join(sources[0][1].split())[:200]
            found = (
                f'Search found {len(sources)} passages. The best match begins: "{quote}…" [{sources[0][0]}] '
            )
        return (
            "This is a scripted reply from the offline demo model, not from an AI. "
            f'Your message was "{question[:120]}". {found}'
            f"This call received {len(messages)} messages, {len(questions)} of them from you. "
            "The map, the timeline and the context window are real: they were recorded while this reply was "
            "being produced. Add an API key and pick a model at the top to get real answers."
        )

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self._reply(messages)))])

    def _stream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        for word in self._reply(messages).split(" "):
            time.sleep(self.delay_s)
            chunk = ChatGenerationChunk(message=AIMessageChunk(word + " "))
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk


def describe_error(error: BaseException) -> str:
    """A short, plain explanation of a provider failure, without provider text that could hold a key."""
    status = getattr(error, "status_code", None)
    if isinstance(error, ModelConfigError):
        return str(error)
    if status == 401:
        return "The provider rejected the API key. Check the key in the .env file."
    if status == 402:
        return "The account has no balance left. Top it up with the provider, then try again."
    if status == 403:
        return "This API key is not allowed to use the selected model."
    if status == 404:
        return "The provider does not know this model name. Check it in the .env file."
    if status == 429:
        return "The provider is limiting how many requests it accepts. Try again in a moment."
    if status == 400:
        return "The provider refused the request as invalid."
    if isinstance(status, int) and status >= 500:
        return "The provider had a problem on its side. Try again in a moment."
    if "Timeout" in type(error).__name__:
        return "The provider took too long to answer."
    if "Connection" in type(error).__name__:
        return "Could not reach the provider. Check the internet connection."
    return f"The run stopped because of an unexpected error ({type(error).__name__})."
