import streamlit as st

from src.ui.components.layout import coming_in_phase, detail_header, live
from src.ui.state import get_session, get_settings

settings = get_settings()
session = get_session(settings)


def body() -> None:
    messages = session.runs.saved_messages(session.conversation_id)
    st.markdown(f"**Short-term memory: {len(messages)} messages saved for this chat**")
    if not messages:
        st.info("Nothing saved yet. Ask something in the workspace first.")
    for message in messages:
        with st.chat_message("user" if message.type == "human" else "assistant"):
            st.text(session.redactor.text(message.text))


detail_header("Memory", "What the app remembers. It is kept in memory only, for this session.")
live(body, session, settings)
coming_in_phase(5, ["Semantic, episodic and procedural memory", "Every memory read and write"])
coming_in_phase(3, ["Scratchpad contents"])
