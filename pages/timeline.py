import streamlit as st

from src.ui.components.layout import detail_header, live
from src.ui.components.timeline import describe
from src.ui.state import get_session, get_settings

settings = get_settings()
session = get_session(settings)


def body() -> None:
    # Options are plain ids, because Streamlit copies them and a live run cannot be copied.
    questions = {run.run_id: run.question for run in session.runs.runs(session.conversation_id)}
    if not questions:
        st.info("Nothing has run yet. Ask something in the workspace first.")
        return
    run_id = st.selectbox(
        "Run", list(questions), index=len(questions) - 1, format_func=lambda item: questions[item][:80]
    )
    events = session.events.events(run_id)
    rows = []
    for event in events:
        what, detail = describe(event)
        rows.append(
            {
                "#": event.seq,
                "Time": f"{event.timestamp.astimezone():%H:%M:%S.%f}"[:-3],
                "What": what,
                "Status": event.status,
                "Took (ms)": event.duration_ms,
                "Detail": detail,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander("Raw events"):
        st.json([event.model_dump(mode="json") for event in events], expanded=1)


detail_header("Timeline", "Every event that was recorded, in order.")
live(body, session, settings)
