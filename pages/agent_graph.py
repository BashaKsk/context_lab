import streamlit as st

from src.events.models import AgentEvent, ModelCallEvent
from src.ui.components.layout import coming_in_phase, detail_header, live
from src.ui.components.timeline import render_timeline
from src.ui.state import get_session, get_settings
from src.ui.visualizations.agent_graph import agent_graph_dot

settings = get_settings()
session = get_session(settings)


def body() -> None:
    runs = session.runs.runs(session.conversation_id)
    events = session.events.events(runs[-1].run_id) if runs else []
    graph, steps = st.columns(2, gap="large")
    with graph:
        st.markdown("**The LangGraph graph as it runs today**")
        st.graphviz_chart(agent_graph_dot(session.runs.edges(), events), width="stretch")
    with steps:
        st.markdown("**Steps in the latest run**")
        render_timeline([event for event in events if isinstance(event, AgentEvent | ModelCallEvent)])


detail_header("Agents", "Which steps run, in what order, and where the latest run is now.")
live(body, session, settings)
coming_in_phase(
    6,
    [
        "Supervisor, knowledge, coding and research agents, and the critic",
        "Routing decisions, tool calls and retries",
        "Step-by-step replay of a finished run",
    ],
)
