"""Every call to a language model goes through here, so each one is captured and measured the same way."""

import json
import threading
from collections.abc import Callable, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ValidationError

from src.events.emitter import EventEmitter, RunCancelled
from src.events.models import ModelCallEvent, Usage
from src.events.snapshots import SnapshotStore
from src.events.tokens import estimate_tokens, scale_to_total
from src.schemas.context import CategoryTokens, ContextBlock, ContextCategory, TokenCount

ATTEMPTS = 3


def can_retry(error: Exception) -> bool:
    """Busy, overloaded or unreachable. A bad key or a bad request will not get better."""
    status = getattr(error, "status_code", None)
    name = type(error).__name__
    return (
        status == 429
        or (isinstance(status, int) and status >= 500)
        or "Timeout" in name
        or "Connection" in name
    )


class UnusableReply(Exception):
    """The model answered twice in a form we could not read."""


class ModelCaller:
    def __init__(
        self,
        model: BaseChatModel,
        *,
        name: str,
        role: str,
        is_demo: bool,
        emitter: EventEmitter,
        snapshots: SnapshotStore,
        cancelled: threading.Event,
        on_usage: Callable[[int], None] = lambda tokens: None,
    ) -> None:
        self._model = model
        self._name = name
        self._role = role
        self._emitter = emitter
        self._snapshots = snapshots
        self._cancelled = cancelled
        self._on_usage = on_usage
        self.is_demo = is_demo

    def stream(self, step: str, messages: Sequence[BaseMessage], blocks: Sequence[ContextBlock]) -> str:
        """Return the full reply. LangGraph forwards the words to the page as they arrive."""
        for attempt in range(1, ATTEMPTS + 1):
            shown = threading.Event()  # set once words reached the page: a second try would repeat them
            try:
                return self._stream_once(step, messages, blocks, attempt, shown)
            except Exception as error:
                if shown.is_set() or attempt == ATTEMPTS or not can_retry(error):
                    raise
                self._cancelled.wait(2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def _stream_once(self, step, messages, blocks, attempt: int, shown: threading.Event) -> str:
        with self._span(step, blocks, attempt=attempt) as (span, split):
            reply = None
            first_token_ms = None
            for chunk in self._model.stream(list(messages)):
                if first_token_ms is None and chunk.text:
                    first_token_ms = span.elapsed_ms()
                    shown.set()
                reply = chunk if reply is None else reply + chunk
                if self._cancelled.is_set():
                    span.finish(
                        "cancelled",
                        time_to_first_token_ms=first_token_ms,
                        output_tokens=estimate_tokens(reply.text),
                    )
                    raise RunCancelled
            if reply is None:
                raise RuntimeError("the model returned nothing")
            span.finish(time_to_first_token_ms=first_token_ms, **self._usage(reply, split))
        return reply.text

    def around(self, step: str, blocks: Sequence[ContextBlock], call: Callable[[], AIMessage]) -> AIMessage:
        """Capture and time a call that LangChain makes for us. Passing problems are tried again."""
        for attempt in range(1, ATTEMPTS + 1):
            if self._cancelled.is_set():
                raise RunCancelled
            try:
                with self._span(step, blocks, attempt=attempt) as (span, split):
                    reply = call()
                    span.finish(**self._usage(reply, split))
                return reply
            except Exception as error:
                if attempt == ATTEMPTS or not can_retry(error):
                    raise
                self._cancelled.wait(2 ** (attempt - 1))
        raise AssertionError("unreachable")

    def structured[Answer: BaseModel](
        self,
        step: str,
        messages: Sequence[BaseMessage],
        blocks: Sequence[ContextBlock],
        schema: type[Answer],
    ) -> Answer:
        """Ask for data in a fixed shape. Tries twice, then raises UnusableReply."""
        # Function calling is the method DeepSeek supports. It needs thinking to be off.
        model = self._model.with_structured_output(schema, method="function_calling", include_raw=True)
        blocks = [*blocks, _tool_block(schema)]
        unreadable = 0
        for attempt in range(1, ATTEMPTS + 1):
            if self._cancelled.is_set():
                raise RunCancelled
            try:
                with self._span(step, blocks, attempt=attempt) as (span, split):
                    result = model.invoke(list(messages))
                    parsed, raw = result["parsed"], result["raw"]
                    fields = self._usage(raw, split)
                    if isinstance(parsed, schema):
                        span.finish(**fields)
                        return parsed
                    problem = result["parsing_error"]
                    kind = "wrong fields" if isinstance(problem, ValidationError) else "no usable data"
                    span.finish("failed", error=f"The reply had {kind}.", **fields)
            except Exception as error:
                if attempt == ATTEMPTS or not can_retry(error):
                    raise
                self._cancelled.wait(2 ** (attempt - 1))
                continue
            unreadable += 1
            if unreadable == 2:
                break
        raise UnusableReply(step)

    def _usage(self, reply: AIMessage, split: Sequence[CategoryTokens]) -> dict:
        fields = _usage_fields(reply, split)
        if usage := fields.get("usage"):
            self._on_usage(usage.input_tokens + usage.output_tokens)
        return fields

    def _span(self, step: str, blocks: Sequence[ContextBlock], attempt: int = 1):
        return _CallSpan(self, step, blocks, attempt)


class _CallSpan:
    """Captures the context, then times the call."""

    def __init__(self, caller: ModelCaller, step: str, blocks: Sequence[ContextBlock], attempt: int) -> None:
        self._view = caller._snapshots.capture(blocks)
        self._manager = caller._emitter.span(
            ModelCallEvent,
            step,
            model=caller._name,
            role=caller._role,
            is_demo_model=caller.is_demo,
            context=self._view,
            input_tokens=self._view.total,
            input_split=self._view.totals,
            attempt=attempt,
        )

    def __enter__(self):
        return self._manager.__enter__(), self._view.totals

    def __exit__(self, *error):
        return self._manager.__exit__(*error)


def _tool_block(schema: type[BaseModel]) -> ContextBlock:
    """The reply format is sent as a tool definition, so it takes up context too."""
    content = json.dumps(convert_to_openai_tool(schema))
    return ContextBlock(
        block_id="reply_format",
        category=ContextCategory.TOOL_DEFINITIONS,
        label="Reply format",
        content=content,
        tokens=estimate_tokens(content),
        trust="system",
    )


def _usage_fields(reply: AIMessage, split: Sequence[CategoryTokens]) -> dict:
    fields: dict = {"stop_reason": reply.response_metadata.get("finish_reason")}
    reported = reply.usage_metadata
    if not reported:
        return {**fields, "output_tokens": estimate_tokens(reply.text)}
    usage = Usage(
        input_tokens=reported["input_tokens"],
        output_tokens=reported["output_tokens"],
        cached_input_tokens=(reported.get("input_token_details") or {}).get("cache_read"),
        reasoning_tokens=(reported.get("output_token_details") or {}).get("reasoning"),
    )
    return {
        **fields,
        "usage": usage,
        "input_tokens": TokenCount(value=usage.input_tokens, method="provider_usage"),
        "output_tokens": TokenCount(value=usage.output_tokens, method="provider_usage"),
        "input_split": scale_to_total(split, usage.input_tokens),
    }
