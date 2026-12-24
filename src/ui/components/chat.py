from collections.abc import Sequence

import streamlit as st

from src.graphs.runner import Run


def render_chat(runs: Sequence[Run]) -> None:
    if not runs:
        st.caption("Ask something above. The map lights up as each part runs.")
    for run in runs:
        with st.chat_message("user"):
            st.text(run.question)
        with st.chat_message("assistant"):
            if run.is_demo_model:
                st.caption("Offline demo model, not an AI")
            if run.text:
                st.markdown(run.text)
            elif run.is_active:
                st.caption("Waiting for the first words…")
            if run.status == "cancelled":
                st.caption("Stopped by you.")
            elif run.status == "failed":
                st.error(run.error or "The run failed.")
