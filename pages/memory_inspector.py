import streamlit as st

from src.events.models import CheckpointEvent, MemoryEvent
from src.memory.service import KINDS
from src.ui.components.layout import detail_header, live
from src.ui.components.timeline import STATUS_ICON, plain
from src.ui.state import get_session, get_settings

settings = get_settings()
session = get_session(settings)
WHAT = {
    "semantic": ("Semantic", "Facts about you and your work."),
    "episodic": ("Episodic", "What happened in earlier tasks."),
    "procedural": ("Procedural", "How you want answers. Saved only after you say yes."),
}


def chat() -> None:
    messages = session.runs.saved_messages(session.conversation_id)
    saves = sum(isinstance(event, CheckpointEvent) for event in session.events.events())
    st.caption(f"{len(messages)} messages in this chat. LangGraph saved {saves} checkpoints in this session.")
    if not messages:
        st.info("Nothing saved yet. Ask something in the workspace first.")
    for message in messages:
        with st.chat_message("user" if message.type == "human" else "assistant"):
            st.text(session.redactor.text(message.text))


def long_term() -> None:
    for column, kind in zip(st.columns(3, gap="medium"), KINDS, strict=True):
        with column:
            title, what = WHAT[kind]
            st.markdown(f"**{title}**")
            st.caption(what)
            records = session.memory.records(kind, include_retired=True)
            if not records:
                st.caption("Empty.")
            for record in reversed(records):
                with st.container(border=True):
                    st.text(session.redactor.text(record.text))
                    state = "in use" if record.active else "replaced, kept for comparison"
                    st.caption(f"{state}. Used {record.uses} times. Importance {record.importance:.1f}.")
                    if st.button("Forget", key=f"forget_{record.id}"):
                        session.memory.delete(record)
                        st.rerun()
    st.markdown("**Reads and writes**")
    events = [event for event in session.events.events() if isinstance(event, MemoryEvent)]
    if not events:
        st.caption("None yet.")
    for event in reversed(events[-30:]):
        st.markdown(
            f"{STATUS_ICON[event.status]} **{event.action}** ({event.memory_kind}): {plain(event.explanation)}"
        )


def scratchpad() -> None:
    entries = session.scratchpad.entries()
    if not entries:
        st.info("Empty. Content lands here when it is moved out of a context window, shortened or held back.")
    for entry in reversed(entries):
        with st.expander(f"{entry.label} · {entry.tokens} tokens · {entry.reason}"):
            st.caption(f"{entry.ref}. Trust: {entry.trust}.")
            st.text(session.redactor.text(entry.content[:6_000]))


detail_header("Memory", "What the app remembers. It is kept in memory only, for this session.")
one, two, three = st.tabs(["This chat", "Long-term memory", "Scratchpad"])
with one:
    live(chat, session, settings)
with two:
    live(long_term, session, settings)
with three:
    live(scratchpad, session, settings)
