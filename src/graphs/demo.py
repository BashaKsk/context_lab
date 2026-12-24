"""Phase 1 demo graph: two nodes that prove the live event path end to end.

It is a plain chat with no retrieval, tools or agents. Later phases replace it.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    SystemMessage,
    message_chunk_to_message,
)
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from src.events.emitter import EventEmitter
from src.events.models import ModelCallEvent, Usage
from src.events.tokens import estimate_tokens, scale_to_total
from src.graphs.context import RunCancelled, RunContext
from src.schemas.context import ContextBlock, ContextCategory, TokenCount

SYSTEM_PROMPT = (
    "You are the assistant in ContextLab, an app that shows how AI context windows work. "
    "Answer clearly and briefly. You have no documents, tools or web access in this version, "
    "so say so when a question needs them."
)


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _emitter(runtime: Runtime[RunContext], agent_name: str) -> EventEmitter:
    context = runtime.context
    return EventEmitter(
        lambda event: runtime.stream_writer({"event": event}),
        run_id=context.run_id,
        session_id=context.session_id,
        agent_name=agent_name,
    )


def to_blocks(messages: list[AnyMessage]) -> list[ContextBlock]:
    """Describe the exact messages sent to the model as labelled blocks."""
    blocks = []
    last = len(messages) - 1
    for index, message in enumerate(messages):
        if isinstance(message, SystemMessage):
            category, label, trust = ContextCategory.SYSTEM, "System instructions", "system"
        elif index == last:
            category, label, trust = ContextCategory.USER, "Current question", "user"
        elif isinstance(message, AIMessage):
            category, label, trust = ContextCategory.HISTORY, "Earlier reply", "derived"
        else:
            category, label, trust = ContextCategory.HISTORY, "Earlier question", "user"
        blocks.append(
            ContextBlock(
                block_id=f"b_{index:02d}",
                category=category,
                label=label,
                content=message.text,
                tokens=estimate_tokens(message.text),
                trust=trust,
            )
        )
    return blocks


def prepare(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    runtime.context.check_cancelled()
    earlier = len(state["messages"]) - 1
    with _emitter(runtime, "assistant").agent_step(
        "prepare", f"Loaded the question and {earlier} earlier messages from this chat."
    ):
        return {}


def answer(state: ChatState, runtime: Runtime[RunContext]) -> dict:
    context = runtime.context
    context.check_cancelled()
    request = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
    view = context.snapshots.capture(to_blocks(request))
    with _emitter(runtime, "assistant").span(
        ModelCallEvent,
        "answer",
        model=context.model_name,
        role="main",
        is_demo_model=context.is_demo_model,
        context=view,
        input_tokens=view.total,
        input_split=view.totals,
    ) as span:
        reply: AIMessageChunk | None = None
        first_token_ms: float | None = None
        for chunk in context.model.stream(request):
            if first_token_ms is None and chunk.text:
                first_token_ms = span.elapsed_ms()
            reply = chunk if reply is None else reply + chunk
            if context.cancelled.is_set():
                span.finish(
                    "cancelled",
                    time_to_first_token_ms=first_token_ms,
                    output_tokens=estimate_tokens(reply.text),
                )
                raise RunCancelled
        if reply is None:
            raise RuntimeError("the model returned nothing")
        span.finish(time_to_first_token_ms=first_token_ms, **_usage_fields(reply, view.totals))
    return {"messages": [message_chunk_to_message(reply)]}


def _usage_fields(reply: AIMessageChunk, split) -> dict:
    metadata = reply.response_metadata
    fields: dict = {"stop_reason": metadata.get("stop_reason") or metadata.get("finish_reason")}
    reported = reply.usage_metadata
    if not reported:
        return {**fields, "output_tokens": estimate_tokens(reply.text)}
    usage = Usage(
        input_tokens=reported["input_tokens"],
        output_tokens=reported["output_tokens"],
        cached_input_tokens=(reported.get("input_token_details") or {}).get("cache_read"),
    )
    return {
        **fields,
        "usage": usage,
        "input_tokens": TokenCount(value=usage.input_tokens, method="provider_usage"),
        "output_tokens": TokenCount(value=usage.output_tokens, method="provider_usage"),
        "input_split": scale_to_total(split, usage.input_tokens),
    }


def build_demo_graph(checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    graph = StateGraph(ChatState, context_schema=RunContext)
    graph.add_node("prepare", prepare)
    graph.add_node("answer", answer)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "answer")
    graph.add_edge("answer", END)
    return graph.compile(checkpointer=checkpointer)
