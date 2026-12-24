"""The execution timeline. Every row is one recorded piece of work."""

from collections.abc import Sequence

import streamlit as st

from src.events.models import (
    AgentEvent,
    ApprovalEvent,
    BudgetEvent,
    CheckpointEvent,
    ContextOperationEvent,
    CritiqueEvent,
    Event,
    MemoryEvent,
    ModelCallEvent,
    PlanEvent,
    RetrievalEvent,
    RoutingEvent,
    RunEvent,
    ToolCallEvent,
)
from src.schemas.rag import RetrievalStage

STATUS_ICON = {
    "started": ":blue[:material/progress_activity:]",
    "completed": ":green[:material/check_circle:]",
    "failed": ":red[:material/error:]",
    "cancelled": ":orange[:material/stop_circle:]",
    "skipped": ":gray[:material/skip_next:]",
}


STAGE_NAME = {
    RetrievalStage.REWRITE: "rewrite the question",
    RetrievalStage.MULTI_QUERY: "more wordings",
    RetrievalStage.HYDE: "invented passage (HyDE)",
    RetrievalStage.DECOMPOSE: "split the question",
    RetrievalStage.DENSE: "by meaning (vectors)",
    RetrievalStage.BM25: "by keywords (BM25)",
    RetrievalStage.RRF: "merge the lists (RRF)",
    RetrievalStage.RERANK: "rerank",
    RetrievalStage.GRADE: "grade the results",
    RetrievalStage.TOP_K: "how many to keep",
    RetrievalStage.COMPRESS: "shorten the passages",
}


def latest_per_span(events: Sequence[Event]) -> list[Event]:
    """One entry per span, in start order, showing its newest state."""
    latest: dict[str, Event] = {}
    for event in events:
        latest[event.span_id] = event
    return list(latest.values())


def plain(text: str) -> str:
    """Stop recorded text from being read as Markdown."""
    for char in "\\`*_[]<>#|:$~":
        text = text.replace(char, "\\" + char)
    return " ".join(text.split())


def describe(event: Event) -> tuple[str, str]:
    match event:
        case RunEvent():
            return "Run", event.detail or event.question[:120]
        case AgentEvent():
            return event.step.replace("_", " ").capitalize(), event.explanation
        case ModelCallEvent():
            parts = [f"{event.input_tokens} tokens in"]
            if event.output_tokens:
                parts.append(f"{event.output_tokens} out")
            if event.time_to_first_token_ms is not None:
                parts.append(f"first words after {milliseconds(event.time_to_first_token_ms)}")
            if event.stop_reason in ("max_tokens", "length"):
                parts.append("reply cut off at the output limit")
            if event.stop_reason == "refusal":
                parts.append("the model declined to answer")
            if event.error:
                parts.append(event.error)
            again = f", attempt {event.attempt}" if event.attempt > 1 else ""
            return f"Model call: {event.step.replace('_', ' ')}{again}", ", ".join(parts)
        case RetrievalEvent():
            return f"Search: {STAGE_NAME[event.stage]}", event.explanation
        case CheckpointEvent():
            noun = "message" if event.message_count == 1 else "messages"
            return "Memory saved", f"{event.message_count} {noun} in short-term memory"
        case ToolCallEvent():
            return f"Tool: {event.tool_name}", event.error or event.arguments[:120]
        case BudgetEvent():
            return "Budget", event.action
        case ContextOperationEvent():
            return event.pattern.replace("_", " ").capitalize(), event.explanation
        case PlanEvent():
            tasks = "; ".join(f"{task.id} {task.agent}: {task.objective}" for task in event.tasks)
            return "Plan", f"{event.explanation} {tasks}".strip()
        case RoutingEvent():
            return f"Route to {event.target}", event.explanation
        case CritiqueEvent():
            problems = " ".join([*event.problems, *event.conflicts])
            return "Critic", f"{event.explanation} {problems}".strip()
        case MemoryEvent():
            return f"Memory {event.action} ({event.memory_kind})", event.explanation
        case ApprovalEvent():
            return f"Approval: {event.action.replace('_', ' ')}", event.explanation
    raise ValueError(f"no timeline text for {event.kind}")


def milliseconds(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def render_timeline(events: Sequence[Event]) -> None:
    # Steps that had nothing to do are on the Timeline page. Here they would hide what happened.
    rows = [
        event
        for event in latest_per_span(events)
        if not (event.status == "skipped" and isinstance(event, ContextOperationEvent))
    ]
    if not rows:
        st.caption("Nothing has run yet.")
        return
    for event in rows:
        title, detail = describe(event)
        took = "running" if event.status == "started" else ""
        if event.duration_ms is not None:
            took = milliseconds(event.duration_ms)
        suffix = f" :gray[{took}]" if took else ""
        st.markdown(f"{STATUS_ICON[event.status]} **{plain(title)}**{suffix}  \n{plain(detail)}")
