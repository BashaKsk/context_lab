"""Draws the compiled graph itself, so the picture cannot drift from the code."""

from collections.abc import Sequence

from src.events.models import (
    AgentEvent,
    CritiqueEvent,
    Event,
    ModelCallEvent,
    PlanEvent,
    RetrievalEvent,
    RoutingEvent,
)

_COLOR = {
    "started": ("#2563EB", "#FFFFFF"),
    "completed": ("#DCFCE7", "#14532D"),
    "failed": ("#FEE2E2", "#7F1D1D"),
    "cancelled": ("#FFEDD5", "#7C2D12"),
    "skipped": ("#F1F5F9", "#475569"),
}


def node_of(event: Event) -> str | None:
    match event:
        case AgentEvent():
            return event.step
        case PlanEvent():
            return "plan"
        case CritiqueEvent():
            return "critic"
        case RetrievalEvent(agent_name="supervisor"):
            return "retrieve"
        case ModelCallEvent(role="main"):
            return "answer"
        case RoutingEvent(source="gather"):
            return "gather"
    return None


def agent_graph_dot(edges: Sequence[tuple[str, str]], events: Sequence[Event]) -> str:
    status: dict[str, str] = {}
    times: dict[str, set[str]] = {}
    for event in events:
        if node := node_of(event):
            status[node] = event.status
            if not isinstance(event, RetrievalEvent):
                times.setdefault(node, set()).add(event.span_id)
    lines = [
        "digraph {",
        'rankdir=LR; bgcolor="transparent";',
        'node [shape=box style="rounded,filled" fontname="sans-serif" fontsize=12 color="#94A3B8"];',
        'edge [color="#94A3B8"];',
    ]
    for node in dict.fromkeys(node for edge in edges for node in edge):
        fill, text = _COLOR.get(status.get(node, ""), ("#FFFFFF", "#1F2937"))
        repeats = len(times.get(node, ()))
        label = node.strip("_").replace("_", " ") + (f" ×{repeats}" if repeats > 1 else "")
        lines.append(f'"{node}" [label="{label}" fillcolor="{fill}" fontcolor="{text}"];')
    lines += [f'"{source}" -> "{target}";' for source, target in edges]
    return "\n".join([*lines, "}"])
