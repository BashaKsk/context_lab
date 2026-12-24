"""Page furniture shared by the workspace and the detail pages."""

from collections.abc import Callable

import streamlit as st

from src.config.models import DEMO_MODEL, ModelConfigError, missing_key, model_choices
from src.config.settings import Settings
from src.graphs.session import SessionContext
from src.ui.components.documents import files_section, settings_section
from src.ui.components.gmail import gmail_connection
from src.ui.state import select_model, selected_model

WORKSPACE = "pages/workspace.py"


def compact_page() -> None:
    """Use the whole window: Streamlit leaves wide margins and a gap above the page."""
    st.html(
        "<style>.stMainBlockContainer{padding:.7rem 1rem .4rem;max-width:100%}"
        ".stMainBlockContainer h3{padding:0}"
        # The header only holds the button that opens the sidebar, so it must not cover the page.
        ".stAppHeader{background:transparent;pointer-events:none}.stAppHeader button{pointer-events:auto}"
        # The button that folds the sidebar sits beside the title instead of above it.
        "[data-testid=stSidebarHeader]{position:absolute;right:.6rem;top:.7rem;height:40px;margin:0;padding:0;z-index:2}"
        "[data-testid=stSidebarUserContent]{padding-top:.7rem;padding-bottom:1rem}"
        "[data-testid=stSidebar] h3{padding:0;line-height:40px}"
        "[data-testid=stSidebar] [data-testid=stHeading] [data-testid=stMarkdownContainer]{margin:0}"
        "[data-testid=stSidebar] .stVerticalBlock{gap:.6rem}</style>"
    )


def fit_panels() -> None:
    """The chat takes the full height of the window. The map's height is set in system_map.css."""
    st.html(
        "<style>"
        ".stMainBlockContainer .stVerticalBlock{gap:.5rem}"
        ".st-key-panel_chat,div:has(>.st-key-panel_chat){height:max(300px,calc(100vh - 94px))!important}"
        # Streamlit fixes the height through the flex size, which would win over the rule above.
        "div:has(>.st-key-panel_chat){flex:0 0 auto!important}"
        "[class*='st-key-sources_'] button{border-radius:999px;min-height:0;padding:.1rem .7rem}"
        "</style>"
    )


def live(render: Callable[[], None], session: SessionContext, settings: Settings) -> None:
    """Redraw `render` while a run is active, then once more when it ends."""
    was_active = session.runs.active is not None

    def body() -> None:
        if was_active and session.runs.active is None:
            st.rerun()
        render()

    # A slot of its own. When a run ends, several panels ask for a redraw at once, and without the slot
    # the next element could land in this panel's place. The chat box disappeared that way.
    with st.container():
        st.fragment(body, run_every=settings.poll_interval_s if was_active else None)()


def detail_header(title: str, summary: str) -> None:
    st.page_link(WORKSPACE, label="Back to workspace", icon=":material/arrow_back:")
    st.header(title)
    st.caption(summary)


def _model_label(name: str) -> str:
    return "Offline demo, no AI" if name == DEMO_MODEL else name.partition(":")[2]


def sidebar(session: SessionContext, settings: Settings) -> None:
    """Everything that is not the map or the chat. It can be folded away to give them more room."""
    busy = session.runs.active is not None
    options = model_choices(settings)
    current = selected_model(settings)
    with st.sidebar:
        st.subheader("ContextLab", anchor=False)
        if st.button("New chat", icon=":material/add:", disabled=busy, width="stretch"):
            session.new_conversation()
            st.rerun()
        if st.button("Stop", icon=":material/stop_circle:", disabled=not busy, width="stretch"):
            session.runs.cancel()
        choice = st.selectbox(
            "Model",
            options,
            index=options.index(current) if current in options else 0,
            format_func=_model_label,
            disabled=busy,
        )
        select_model(choice)
        try:
            if variable := missing_key(choice, settings):
                st.warning(f"Add `{variable}` to the `.env` file, then refresh this page.")
        except ModelConfigError as error:
            st.error(str(error))
        files_section(session)
        with st.expander("Gmail", icon=":material/mail:"):
            gmail_connection(session, settings)
        settings_section(session)
        if st.button("Evaluate", icon=":material/science:", width="stretch"):
            st.switch_page("pages/evaluation_lab.py")
