import streamlit as st

from src.ui.components.layout import compact_page

st.set_page_config(
    page_title="ContextLab", page_icon=":material/neurology:", layout="wide", initial_sidebar_state=260
)
compact_page()

# One workspace, with detail pages opened from it. There is no page list to browse.
st.navigation(
    [
        st.Page("pages/workspace.py", title="ContextLab", default=True),
        st.Page("pages/agent_graph.py", title="Agents"),
        st.Page("pages/knowledge_base.py", title="Retrieval"),
        st.Page("pages/context_inspector.py", title="Context"),
        st.Page("pages/memory_inspector.py", title="Memory"),
        st.Page("pages/timeline.py", title="Timeline"),
        st.Page("pages/evaluation_lab.py", title="Evaluation"),
    ],
    position="hidden",
).run()
