import streamlit as st

from src.events.models import (
    AgentEvent,
    CritiqueEvent,
    ModelCallEvent,
    PlanEvent,
    RoutingEvent,
    ToolCallEvent,
)
from src.ui.components.layout import detail_header, live
from src.ui.components.timeline import STATUS_ICON, latest_per_span, milliseconds, plain
from src.ui.state import get_session, get_settings
from src.ui.visualizations.agent_graph import agent_graph_dot

settings = get_settings()
session = get_session(settings)


def body() -> None:
    questions = {run.run_id: run.question for run in session.runs.runs(session.conversation_id)}
    events = []
    if questions:
        pick, replay = st.columns([2, 3], gap="large")
        run_id = pick.selectbox(
            "Run", list(questions), index=len(questions) - 1, format_func=lambda item: questions[item][:80]
        )
        events = session.events.events(run_id)
        if session.runs.active is None and len(events) > 1:
            step = replay.slider(
                "Replay: drag to step through the recorded events", 1, len(events), len(events), key=run_id
            )
            if step < len(events):
                replay.caption(f"Replay of a finished run, at event {step} of {len(events)}.")
            events = events[:step]
    st.graphviz_chart(agent_graph_dot(session.runs.edges(), events), width="stretch")
    if not questions:
        st.info("Nothing has run yet. Ask something in the workspace first.")
        return
    left, right = st.columns(2, gap="large")
    with left:
        tasks(events)
    with right:
        decisions(events)
        tools(events)


def tasks(events) -> None:
    st.markdown("**Tasks**")
    planned = [task for event in events if isinstance(event, PlanEvent) for task in event.tasks]
    planned += [task for event in events if isinstance(event, CritiqueEvent) for task in event.follow_ups]
    work = {event.task_id: event for event in events if isinstance(event, AgentEvent) and event.task_id}
    if not planned:
        st.caption("No tasks were handed out in this run.")
    for task in {task.id: task for task in planned}.values():
        event = work.get(task.id)
        with st.container(border=True):
            state = {None: "waiting", "started": "working"}.get(
                event and event.status, event and event.status
            )
            icon = STATUS_ICON[event.status if event else "skipped"]
            took = f", {milliseconds(event.duration_ms)}" if event and event.duration_ms else ""
            st.markdown(f"{icon} **{task.agent}** :gray[{task.id}, {state}{took}]  \n{plain(task.objective)}")
            calls = [
                item
                for item in latest_per_span(events)
                if isinstance(item, ModelCallEvent) and item.task_id == task.id and item.role == "worker"
            ]
            details = [f"{len(calls)} model calls", f"{sum(c.input_tokens.value for c in calls):,} tokens in"]
            if task.depends_on:
                details.append(f"waited for {', '.join(task.depends_on)}")
            st.caption(", ".join(details))


def decisions(events) -> None:
    st.markdown("**Decisions**")
    shown = [
        event
        for event in latest_per_span(events)
        if isinstance(event, PlanEvent | RoutingEvent | CritiqueEvent)
    ]
    if not shown:
        st.caption("None yet.")
    for event in shown:
        if isinstance(event, RoutingEvent):
            st.markdown(
                f"→ **{plain(event.target)}** :gray[{plain(event.reason)}]  \n{plain(event.explanation)}"
            )
            continue
        name = "Plan" if isinstance(event, PlanEvent) else "Verifier"
        st.markdown(f"{STATUS_ICON[event.status]} **{name}**  \n{plain(event.explanation)}")
        for problem in (*event.problems, *event.conflicts) if isinstance(event, CritiqueEvent) else ():
            st.markdown(f"- {plain(problem)}")


def tools(events) -> None:
    st.markdown("**Tool calls**")
    calls = [event for event in latest_per_span(events) if isinstance(event, ToolCallEvent)]
    if not calls:
        st.caption("None in this run.")
        return
    st.dataframe(
        [
            {
                "Agent": event.agent_name,
                "Tool": event.tool_name,
                "Status": event.status,
                "Attempt": event.attempt,
                "Arguments": event.arguments,
                "Took (ms)": event.duration_ms,
                "Tokens out": str(event.output_tokens or ""),
                "Problem": event.error or "",
            }
            for event in calls
        ],
        hide_index=True,
        width="stretch",
    )


detail_header("Agents", "Which steps run, who did what, and why the work went that way.")
st.page_link("pages/timeline.py", label="See every recorded event in order", icon=":material/list:")
live(body, session, settings)
