import streamlit as st

from src.ui.components.context_panel import model_calls, render_blocks, render_call
from src.ui.components.layout import detail_header, live
from src.ui.components.operations import operations, render_operation
from src.ui.state import get_session, get_settings
from src.ui.visualizations.patterns import TITLES

settings = get_settings()
session = get_session(settings)


def questions() -> dict[str, str]:
    return {run.run_id: run.question for run in session.runs.runs(session.conversation_id)}


def sent() -> None:
    asked = questions()
    # Options are ids, so the choice holds while the chosen call is still changing.
    calls = {call.span_id: call for call in model_calls(session.events.events()) if call.run_id in asked}
    if not calls:
        st.info("No model call yet. Ask something in the workspace first.")
        return

    def label(span_id: str) -> str:
        call = calls[span_id]
        step = call.step.replace("_", " ")
        return f"{call.timestamp.astimezone():%H:%M:%S}  {call.agent_name}, {step}: {asked[call.run_id][:60]}"

    call = calls[st.selectbox("Model call", list(calls), index=len(calls) - 1, format_func=label)]
    chart, text = st.columns([2, 3], gap="large")
    with chart:
        render_call(call, "detail_context_window")
    with text:
        st.markdown("**Exactly what was sent**")
        st.caption("Secrets and personal data are hidden here. The model received the original text.")
        render_blocks(call, session.snapshots)


def changed() -> None:
    asked = questions()
    if not asked:
        st.info("Nothing has run yet. Ask something in the workspace first.")
        return
    a, b, c = st.columns(3)
    run_id = a.selectbox(
        "Question", list(asked), index=len(asked) - 1, format_func=lambda item: asked[item][:80]
    )
    events = operations(session.events.events(run_id))
    agents = list(dict.fromkeys(event.agent_name for event in events))
    agent = b.selectbox("Agent", ["All", *agents])
    everything = c.toggle("Also show steps that changed nothing")
    shown = [
        event
        for event in events
        if (agent == "All" or event.agent_name == agent) and (everything or event.status != "skipped")
    ]
    if not shown:
        st.info("No step changed the context in this run.")
    for event in shown:
        with st.container(border=True):
            render_operation(event, session.snapshots, details=True)
            if event.status == "completed":
                with st.expander("Before and after, in full"):
                    before, after = st.columns(2)
                    for column, title, view in [
                        (before, "Before", event.input_context),
                        (after, "After", event.output_context),
                    ]:
                        with column:
                            st.markdown(f"**{title}: {view.total} tokens**")
                            blocks = session.snapshots.get(view.snapshot_id)
                            if blocks is None:
                                st.caption("The full text was dropped to stay within the session limit.")
                            for block in blocks or ():
                                st.caption(f"{block.label} · {block.tokens} tokens")
                                st.text(block.content[:1_500])


detail_header(
    "Context", f"What each model call received, and the {len(TITLES)} ways it can be changed first."
)
one, two = st.tabs(["What was sent", "What was changed"])
with one:
    live(sent, session, settings)
with two:
    live(changed, session, settings)
