"""What a model call really received."""

from collections.abc import Sequence

import streamlit as st

from src.events.models import Event, ModelCallEvent
from src.events.snapshots import SnapshotStore
from src.graphs.session import SessionContext
from src.ui.visualizations.context_usage import contents_html, short, usage_html
from src.ui.visualizations.context_window import CATEGORY_STYLE, context_window_figure

COMPACT_AT = (4_000, 8_000, 16_000, 32_000, 64_000, 128_000)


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


def render_context_summary(events: Sequence[Event], session: SessionContext) -> None:
    """How full the newest model call was, against the limit where compacting starts."""
    calls = model_calls(events)
    call = calls[-1] if calls else None
    limit = session.context.working_limit
    st.html(usage_html(call.input_tokens.value if call else 0, limit, call.input_split if call else ()))
    compact_at(session)
    if not call:
        st.caption("Ask something to see what the model receives.")
        return
    st.html(contents_html(call.context.blocks))
    reply = f"The reply used {call.output_tokens} tokens. " if call.output_tokens else ""
    counted = "The total is exact, the split is estimated." if call.usage else "Counts are estimated."
    st.caption(f"Last model call: {call.step.replace('_', ' ')}. {reply}{counted}")


def compact_at(session: SessionContext) -> None:
    current = session.context.working_limit
    choices = sorted({*COMPACT_AT, current})
    label, choice = st.columns([3, 2], vertical_alignment="center")
    label.markdown("Compact at")
    limit = choice.selectbox(
        "Compact at",
        choices,
        index=choices.index(current),
        format_func=short,
        disabled=session.runs.active is not None,
        label_visibility="collapsed",
    )
    st.caption(
        "Above this, older and longer items are shortened first. It applies from your next question."
        if session.context.enabled
        else "Context engineering is off in Settings, so nothing is shortened."
    )
    if limit != current:
        session.context = session.context.model_copy(update={"working_limit": limit})
        st.rerun(scope="fragment")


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
