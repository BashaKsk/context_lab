"""The live context window: one stacked bar in seven fixed categories."""

from collections.abc import Sequence

import plotly.graph_objects as go

from src.schemas.context import CategoryTokens, ContextCategory

# Colour follows the category, never its size, so a category looks the same in every chart.
CATEGORY_STYLE: dict[ContextCategory, tuple[str, str]] = {
    ContextCategory.SYSTEM: ("System instructions", "#257de0"),
    ContextCategory.USER: ("Your message", "#f47230"),
    ContextCategory.HISTORY: ("Conversation history", "#00b894"),
    ContextCategory.TOOL_DEFINITIONS: ("Tool definitions", "#f2a600"),
    ContextCategory.TOOL_OUTPUTS: ("Tool outputs", "#ee7fac"),
    ContextCategory.RETRIEVED: ("Retrieved documents", "#008a17"),
    ContextCategory.MEMORIES: ("Memories", "#6a4ce2"),
}


def short(tokens: int) -> str:
    """16000 -> 16K, 1250 -> 1.2K, 114 -> 114"""
    return f"{tokens / 1_000:.1f}".removesuffix(".0") + "K" if tokens >= 1_000 else str(tokens)


def context_window_figure(split: Sequence[CategoryTokens]) -> go.Figure:
    figure = go.Figure()
    for item in split:
        name, color = CATEGORY_STYLE[item.category]
        figure.add_bar(
            x=[item.tokens.value],
            y=["context"],
            orientation="h",
            name=name,
            marker={"color": color, "line": {"color": "#ffffff", "width": 2}},
            hovertemplate=f"{name}<br>{item.tokens} tokens<extra></extra>",
        )
    figure.update_layout(
        barmode="stack",
        height=150,
        margin={"l": 0, "r": 0, "t": 8, "b": 0},
        legend={"orientation": "h", "yanchor": "top", "y": -0.45, "x": 0, "traceorder": "normal"},
        showlegend=True,
        xaxis={"title": None, "gridcolor": "#e5e7eb", "zeroline": False, "tickformat": ",d", "nticks": 6},
        yaxis={"visible": False},
        bargap=0.35,
    )
    return figure
