import streamlit as st

from src.ui.components.context_panel import model_calls, render_blocks, render_call
from src.ui.components.layout import coming_in_phase, detail_header, live
from src.ui.state import get_session, get_settings

settings = get_settings()
session = get_session(settings)


def body() -> None:
    questions = {run.run_id: run.question for run in session.runs.runs(session.conversation_id)}
    # Options are ids, so the choice holds while the chosen call is still changing.
    calls = {call.span_id: call for call in model_calls(session.events.events()) if call.run_id in questions}
    if not calls:
        st.info("No model call yet. Ask something in the workspace first.")
        return

    def label(span_id: str) -> str:
        call = calls[span_id]
        return f"{call.timestamp.astimezone():%H:%M:%S}  {questions[call.run_id][:80]}"

    call = calls[st.selectbox("Model call", list(calls), index=len(calls) - 1, format_func=label)]
    chart, text = st.columns([2, 3], gap="large")
    with chart:
        render_call(call, "detail_context_window")
    with text:
        st.markdown("**Exactly what was sent**")
        st.caption("Secrets and personal data are hidden here. The model received the original text.")
        render_blocks(call, session.snapshots)


detail_header("Context", "What each model call received, piece by piece.")
live(body, session, settings)
coming_in_phase(
    3,
    [
        "Before and after views for every technique on the map",
        "What was removed, kept or moved to the scratchpad, and why",
    ],
)
