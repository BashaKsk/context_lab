from collections.abc import Sequence
from pathlib import Path

import streamlit as st

from src.events.models import Event
from src.ui.visualizations.system_map import map_data, page_for

_HERE = Path(__file__).parent
_component = st.components.v2.component(
    "contextlab_system_map",
    html='<div class="map"></div>',
    css=(_HERE / "system_map.css").read_text(),
    js=(_HERE / "system_map.js").read_text(),
)


def render_system_map(events: Sequence[Event], limit: int) -> None:
    """`limit` is where compacting starts. The context window is measured against it."""
    result = _component(
        key="system_map", data=map_data(events, limit), height="content", on_open_change=lambda: None
    )
    if result.open and (page := page_for(result.open)):
        st.switch_page(page)
