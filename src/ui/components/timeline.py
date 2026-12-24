"""The execution timeline. Every row is one recorded piece of work."""

from collections.abc import Sequence

import streamlit as st

from src.events.models import (
    AgentEvent,
    BudgetEvent,
    CheckpointEvent,
    ContextOperationEvent,
    Event,
    ModelCallEvent,
    RunEvent,
    ToolCallEvent,
)

_STATUS_ICON = {
    "started": ":blue[:material/progress_activity:]",
    "completed": ":green[:material/check_circle:]",
    "failed": ":red[:material/error:]",
    "cancelled": ":orange[:material/stop_circle:]",
    "skipped": ":gray[:material/skip_next:]",
}


def latest_per_span(events: Sequence[Event]) -> list[Event]:
    """One entry per span, in start order, showing its newest state."""
    latest: dict[str, Event] = {}
    for event in events:
        latest[event.span_id] = event
    return list(latest.values())


def _plain(text: str) -> str:
    """Stop recorded text from being read as Markdown."""
    for char in "\\`*_[]<>#|:$~":
        text = text.replace(char, "\\" + char)
    return " ".join(text.split())


def describe(event: Event) -> tuple[str, str]:
    match event:
        case RunEvent():
            return "Run", event.detail or event.question[:120]
        case AgentEvent():
            return f"Step: {event.step}", event.explanation
        case ModelCallEvent():
            parts = [f"{event.input_tokens} tokens in"]
            if event.output_tokens:
                parts.append(f"{event.output_tokens} out")
            if event.time_to_first_token_ms is not None:
                parts.append(f"first words after {_duration(event.time_to_first_token_ms)}")
            if event.stop_reason in ("max_tokens", "length"):
                parts.append("reply cut off at the output limit")
            if event.stop_reason == "refusal":
                parts.append("the model declined to answer")
            return f"Model call ({event.model.partition(':')[2]})", ", ".join(parts)
        case CheckpointEvent():
            noun = "message" if event.message_count == 1 else "messages"
            return "Memory saved", f"{event.message_count} {noun} in short-term memory"
        case ToolCallEvent():
            return f"Tool: {event.tool_name}", event.error or event.arguments[:120]
        case BudgetEvent():
            return "Budget", event.action
        case ContextOperationEvent():
            return event.pattern.replace("_", " ").capitalize(), event.explanation
    raise ValueError(f"no timeline text for {event.kind}")


def _duration(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def render_timeline(events: Sequence[Event]) -> None:
    rows = latest_per_span(events)
    if not rows:
        st.caption("Nothing has run yet.")
        return
    for event in rows:
        title, detail = describe(event)
        took = "running" if event.status == "started" else ""
        if event.duration_ms is not None:
            took = _duration(event.duration_ms)
        suffix = f" :gray[{took}]" if took else ""
        st.markdown(f"{_STATUS_ICON[event.status]} **{_plain(title)}**{suffix}  \n{_plain(detail)}")
