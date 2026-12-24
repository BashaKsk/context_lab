"""Shows what context engineering did, with one picture per technique."""

from collections.abc import Sequence

import streamlit as st

from src.context_engineering.engine import SWITCHABLE
from src.events.models import BudgetEvent, ContextOperationEvent, Event
from src.events.snapshots import SnapshotStore
from src.graphs.session import SessionContext
from src.schemas.engineering import ContextSettings
from src.ui.components.timeline import STATUS_ICON, milliseconds, plain
from src.ui.visualizations.patterns import TITLES, picture


def operations(events: Sequence[Event]) -> list[ContextOperationEvent]:
    return [event for event in events if isinstance(event, ContextOperationEvent)]


def render_operation(
    event: ContextOperationEvent, snapshots: SnapshotStore, *, details: bool = False
) -> None:
    before, after = event.tokens_before.value, event.tokens_after.value
    saved = f" · {before - after:,} fewer tokens" if after < before else ""
    st.markdown(
        f"{STATUS_ICON[event.status]} **{TITLES[event.pattern]}** :gray[{plain(event.agent_name)}{saved}]  \n"
        f"{plain(event.explanation)}"
    )
    if html := picture(event, snapshots):
        st.html(html)
    if details:
        kind = "Lossless" if event.fidelity == "lossless" else "Lossy"
        original = "the original is in the scratchpad" if event.scratchpad_refs else "nothing was moved out"
        st.caption(
            f"{kind}, {original}. {event.tokens_before} tokens before, {event.tokens_after} after, "
            f"took {milliseconds(event.duration_ms or 0)}."
        )


def render_changes(events: Sequence[Event], snapshots: SnapshotStore) -> None:
    """The short list for the workspace: only what really changed something."""
    done = [event for event in operations(events) if event.status == "completed"]
    for event in reversed(done[-8:]):
        with st.container(border=True):
            render_operation(event, snapshots)
    if not done:
        checked = any(isinstance(event, BudgetEvent) for event in events)
        st.caption("Every step was checked, and none had to change anything." if checked else "Nothing yet.")


def context_settings_form(session: SessionContext) -> None:
    current = session.context
    with st.form("context_settings"):
        enabled = st.toggle("Context engineering", current.enabled)
        limit = st.number_input(
            "Working limit (tokens)",
            2_000,
            200_000,
            current.working_limit,
            step=1_000,
            help="A teaching limit, so that something happens on screen. The model accepts far more.",
        )
        names = {str(pattern): TITLES[pattern] for pattern in SWITCHABLE}
        running = st.multiselect(
            "Steps that may run",
            list(names),
            default=[name for name in names if name not in current.switched_off],
            format_func=names.get,
        )
        if st.form_submit_button("Apply"):
            session.context = ContextSettings.model_validate(
                {
                    **current.model_dump(),
                    "enabled": enabled,
                    "working_limit": limit,
                    "switched_off": frozenset(names) - set(running),
                }
            )
            st.rerun()
