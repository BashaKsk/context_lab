"""What a model call really received."""

from collections.abc import Sequence

import streamlit as st

from src.events.models import Event, ModelCallEvent
from src.events.snapshots import SnapshotStore
from src.ui.visualizations.context_window import CATEGORY_STYLE, context_window_figure


def model_calls(events: Sequence[Event]) -> list[ModelCallEvent]:
    """One entry per call, showing its newest state."""
    latest: dict[str, ModelCallEvent] = {}
    for event in events:
        if isinstance(event, ModelCallEvent):
            latest[event.span_id] = event
    return list(latest.values())


def render_call(call: ModelCallEvent, key: str) -> None:
    left, right = st.columns(2)
    left.metric("Tokens in", str(call.input_tokens))
    right.metric("Tokens out", str(call.output_tokens) if call.output_tokens else "…")
    st.plotly_chart(
        context_window_figure(call.input_split),
        key=key,
        config={"displayModeBar": False},
        alt="Stacked bar of tokens sent to the model, by category",
    )
    if call.usage:
        st.caption("Totals are exact, from the provider. The split between categories is an estimate.")
    else:
        st.caption("~ means estimated, at about 4 characters per token.")


def render_context_summary(events: Sequence[Event]) -> None:
    calls = model_calls(events)
    if calls:
        render_call(calls[-1], "context_window")
    else:
        st.caption("Shows what the model receives, by type.")


def render_blocks(call: ModelCallEvent, snapshots: SnapshotStore) -> None:
    blocks = snapshots.get(call.context.snapshot_id)
    if blocks is None:
        st.caption("The full text was dropped to stay within the session limit.")
        return
    for block in blocks:
        name, _ = CATEGORY_STYLE[block.category]
        with st.expander(f"{block.label} · {block.tokens} tokens", expanded=len(blocks) <= 4):
            st.caption(f"{name}. Trust: {block.trust}.")
            st.text(block.content)
