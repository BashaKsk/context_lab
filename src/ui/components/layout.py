"""Page furniture shared by the workspace and the detail pages."""

from collections.abc import Callable

import streamlit as st

from src.config.models import DEMO_MODEL, ModelConfigError, missing_key, model_choices
from src.config.settings import Settings
from src.graphs.session import SessionContext
from src.ui.components.documents import documents_button, settings_button
from src.ui.state import select_model, selected_model

WORKSPACE = "pages/workspace.py"


def compact_page() -> None:
    """Use the whole window: Streamlit leaves wide margins and a gap above the page."""
    st.html(
        "<style>.stMainBlockContainer{padding:.7rem 1rem .4rem;max-width:100%}"
        ".stMainBlockContainer h3{padding:0}</style>"
    )


def fit_panels() -> None:
    """The chat takes the full height of the window. The other panels fill the space under the map."""
    st.html(
        "<style>"
        ".stMainBlockContainer .stVerticalBlock{gap:.5rem}"
        "[class*='st-key-panel_'],div:has(>[class*='st-key-panel_'])"
        # What the map leaves free. Its own height is set in system_map.css.
        "{height:max(170px,calc(100vh - max(360px,56vh - 66px) - 125px))!important}"
        ".st-key-panel_chat,div:has(>.st-key-panel_chat){height:max(300px,calc(100vh - 124px))!important}"
        # Streamlit fixes the height through the flex size, which would win over the rules above.
        "div:has(>[class*='st-key-panel_']){flex:0 0 auto!important}"
        # A narrow window has no room for the name and the icons, so the button labels stay readable.
        "@media(max-width:1100px){.stColumn:has(.st-key-app_title):not(:has(.stColumn)),"
        ".st-key-top_bar button [data-testid=stIconMaterial],"
        ".st-key-top_bar button span:has(>[data-testid=stIconMaterial]){display:none}"
        ".st-key-top_bar button *{gap:0;margin:0}"
        ".st-key-top_bar button,.st-key-top_bar button p{padding:.1rem;font-size:12.5px}"
        ".st-key-panel_context .stColumn{min-width:100%}"
        ".st-key-panel_context .stHorizontalBlock{flex-wrap:wrap}"
        ".st-key-panel_context .stColumn .stColumn{min-width:0}}"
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


def top_bar(session: SessionContext, settings: Settings) -> None:
    busy = session.runs.active is not None
    options = model_choices(settings)
    current = selected_model(settings)
    title, model, files, tune, evaluation, new, stop = st.container(key="top_bar").columns(
        [132, 146, 124, 134, 118, 121, 95], vertical_alignment="center", gap="xsmall"
    )
    title.container(key="app_title").markdown("### ContextLab")
    choice = model.selectbox(
        "Model",
        options,
        index=options.index(current) if current in options else 0,
        format_func=_model_label,
        disabled=busy,
        label_visibility="collapsed",
    )
    select_model(choice)
    with files:
        documents_button(session)
    with tune:
        settings_button(session)
    if evaluation.button("Evaluate", icon=":material/science:", width="stretch"):
        st.switch_page("pages/evaluation_lab.py")
    if new.button("New chat", icon=":material/add:", disabled=busy, width="stretch"):
        session.new_conversation()
        st.rerun()
    if stop.button("Stop", icon=":material/stop_circle:", disabled=not busy, width="stretch"):
        session.runs.cancel()
    try:
        if variable := missing_key(choice, settings):
            st.warning(f"Add `{variable}` to the `.env` file, then refresh this page.")
    except ModelConfigError as error:
        st.error(str(error))
