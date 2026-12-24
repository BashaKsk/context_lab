"""Everything on one screen: the system map, the chat, the context window and the timeline."""

import streamlit as st

from src.config.models import ModelConfigError
from src.graphs.runner import RunInProgress
from src.ui.components.chat import render_chat
from src.ui.components.context_panel import render_context_summary
from src.ui.components.layout import live, top_bar
from src.ui.components.system_map import render_system_map
from src.ui.components.timeline import render_timeline
from src.ui.state import get_session, get_settings, selected_model

PANEL_HEIGHT = 300

settings = get_settings()
session = get_session(settings)


def latest_events():
    runs = session.runs.runs(session.conversation_id)
    return session.events.events(runs[-1].run_id) if runs else []


def system_map() -> None:
    render_system_map(latest_events())


def chat() -> None:
    with st.container(height=PANEL_HEIGHT, autoscroll=True):
        render_chat(session.runs.runs(session.conversation_id), session.redactor)


def context() -> None:
    with st.container(height=PANEL_HEIGHT):
        render_context_summary(latest_events())


def timeline() -> None:
    with st.container(height=PANEL_HEIGHT, autoscroll=True):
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
            search=session.search,
        )
    except (ModelConfigError, RunInProgress) as error:
        st.error(str(error))
    else:
        st.rerun()


top_bar(session, settings)
ask()
live(system_map, session, settings)
left, middle, right = st.columns([5, 4, 4], gap="medium")
with left:
    section("Chat", "pages/memory_inspector.py")
    live(chat, session, settings)
with middle:
    section("Context window", "pages/context_inspector.py")
    live(context, session, settings)
with right:
    section("Timeline", "pages/timeline.py")
    live(timeline, session, settings)
