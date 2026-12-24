"""Actions that wait for the user's yes."""

import streamlit as st

from src.graphs.session import SessionContext
from src.schemas.agents import Approval, Decision


def render_approvals(session: SessionContext) -> None:
    run = session.runs.active
    for approval in run.approvals if run else ():
        if approval.id not in run.decisions:
            with st.container(border=True):
                _ask(session, approval)


def _ask(session: SessionContext, approval: Approval) -> None:
    st.markdown(f"**Allow this? {approval.action.replace('_', ' ').capitalize()}**")
    st.caption(approval.reason)
    editable = approval.action != "save_instruction"
    if editable:
        edited = {
            name: st.text_input(name.replace("_", " ").capitalize(), str(value), key=f"{approval.id}_{name}")
            for name, value in approval.arguments.items()
        }
    else:
        edited = approval.arguments
        for value in approval.arguments.values():
            st.text(value)
    with st.container(horizontal=True):
        if st.button("Allow", key=f"yes_{approval.id}", type="primary"):
            changed = edited != {name: str(value) for name, value in approval.arguments.items()}
            choice = "edit" if editable and changed else "approve"
            session.runs.decide(approval.id, Decision(choice=choice, arguments=edited if changed else {}))
        if st.button("Don't allow", key=f"no_{approval.id}"):
            session.runs.decide(approval.id, Decision(choice="reject"))
