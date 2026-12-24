"""One full screen: the chat along the right side, and the live map, context window and timeline to its left."""

import streamlit as st

from src.config.models import ModelConfigError
from src.graphs.runner import RunInProgress
from src.ui.components.approvals import render_approvals
from src.ui.components.chat import render_chat
from src.ui.components.context_panel import render_context_summary
from src.ui.components.layout import fit_panels, live, top_bar
from src.ui.components.operations import render_changes
from src.ui.components.system_map import render_system_map
from src.ui.components.timeline import render_timeline
from src.ui.state import get_session, get_settings, selected_model

PANEL_HEIGHT = 300  # a starting size: fit_panels() fits the panels to the window

settings = get_settings()
session = get_session(settings)


def latest_events():
    runs = session.runs.runs(session.conversation_id)
    return session.events.events(runs[-1].run_id) if runs else []


def system_map() -> None:
    render_system_map(latest_events())


def chat() -> None:
    with st.container(height=PANEL_HEIGHT, autoscroll=True, key="panel_chat"):
        render_chat(session.runs.runs(session.conversation_id), session.redactor)
        render_approvals(session)


def context() -> None:
    with st.container(height=PANEL_HEIGHT, key="panel_context"):
        events = latest_events()
        render_context_summary(events)
        render_changes(events, session.snapshots)


def timeline() -> None:
    with st.container(height=PANEL_HEIGHT, autoscroll=True, key="panel_timeline"):
        render_timeline(latest_events())


def section(title: str, page: str) -> None:
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.markdown(f"**{title}**", width="content")
        st.page_link(page, label="Open")


def ask() -> None:
    # Inside a container the box stays in place instead of sticking to the bottom of the screen.
    question = st.container().chat_input("Ask a question", disabled=session.runs.active is not None)
    if not question:
        return
    try:
        session.runs.start(
            question,
            conversation_id=session.conversation_id,
            model_name=selected_model(settings),
            settings=settings,
            corpus=session.knowledge.corpus,
            options=session.options(),
        )
    except (ModelConfigError, RunInProgress) as error:
        st.error(str(error))
    else:
        st.rerun()


fit_panels()
everything, chat_column = st.columns([3, 1], gap="small")
with everything:
    top_bar(session, settings)
    live(system_map, session, settings)
    left, right = st.columns(2, gap="small")
    with left:
        section("Context window", "pages/context_inspector.py")
        live(context, session, settings)
    with right:
        section("Timeline", "pages/timeline.py")
        live(timeline, session, settings)
with chat_column:
    section("Chat", "pages/memory_inspector.py")
    live(chat, session, settings)
    ask()
