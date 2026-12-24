"""Draws the compiled graph itself, so the picture cannot drift from the code."""

from collections.abc import Sequence

from src.events.models import Event

_COLOR = {
    "started": ("#2563EB", "#FFFFFF"),
    "completed": ("#DCFCE7", "#14532D"),
    "failed": ("#FEE2E2", "#7F1D1D"),
    "cancelled": ("#FFEDD5", "#7C2D12"),
    "skipped": ("#F1F5F9", "#475569"),
}


def agent_graph_dot(edges: Sequence[tuple[str, str]], events: Sequence[Event]) -> str:
    status = {event.step: event.status for event in events}
    lines = [
        "digraph {",
        'rankdir=LR; bgcolor="transparent";',
        'node [shape=box style="rounded,filled" fontname="sans-serif" fontsize=12 color="#94A3B8"];',
        'edge [color="#94A3B8"];',
    ]
    for node in dict.fromkeys(node for edge in edges for node in edge):
        fill, text = _COLOR.get(status.get(node, ""), ("#FFFFFF", "#1F2937"))
        lines.append(f'"{node}" [label="{node.strip("_")}" fillcolor="{fill}" fontcolor="{text}"];')
    lines += [f'"{source}" -> "{target}";' for source, target in edges]
    return "\n".join([*lines, "}"])
