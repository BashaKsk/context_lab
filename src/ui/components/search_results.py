"""Shows why each passage ranked where it did."""

from collections.abc import Sequence

import streamlit as st

from src.events.models import Event, RetrievalEvent
from src.events.redaction import Redactor
from src.schemas.rag import RetrievalStage, RetrievedChunk
from src.ui.components.timeline import STAGE_NAME, STATUS_ICON, latest_per_span, milliseconds, plain

SHORT_NAME = {
    RetrievalStage.DENSE: "Vectors",
    RetrievalStage.BM25: "BM25",
    RetrievalStage.RRF: "RRF",
    RetrievalStage.RERANK: "Rerank",
    RetrievalStage.GRADE: "Grade",
}


def render_stages(events: Sequence[Event]) -> None:
    stages = [event for event in latest_per_span(events) if isinstance(event, RetrievalEvent)]
    if not stages:
        st.caption("No search has run yet.")
        return
    for event in stages:
        counts = f" · {event.candidates_in:,} → {event.candidates_out:,}" if event.candidates_out else ""
        took = f" · {milliseconds(event.duration_ms)}" if event.duration_ms is not None else ""
        name = STAGE_NAME[event.stage].capitalize()
        title = f"{STATUS_ICON[event.status]} **{name}**{counts}{took}  \n{plain(event.explanation)}"
        if not (event.hits or event.queries):
            with st.container(border=True):
                st.markdown(title)
            continue
        with st.expander(title):
            if event.queries:
                st.caption("Searched with")
                for query in event.queries:
                    st.text(query)
            if event.hits:
                rows = [{"Rank": hit.rank, "Score": hit.score, "Passage": hit.label} for hit in event.hits]
                st.dataframe(rows, hide_index=True, width="stretch")


def render_ranks(found: Sequence[RetrievedChunk]) -> None:
    """The final passages, with their rank at every stage side by side."""
    if not found:
        st.info("Nothing matched. Try other words, or remove a filter.")
        return
    used = [stage for stage in SHORT_NAME if any(item.score(stage) for item in found)]
    rows = []
    for number, item in enumerate(found, 1):
        ranks = {SHORT_NAME[stage]: score.rank if (score := item.score(stage)) else None for stage in used}
        rows.append({"Final": number, **ranks, "Passage": item.chunk.label})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Each column is the rank a step gave. Empty means that step did not find the passage.")


def render_passages(found: Sequence[RetrievedChunk], redactor: Redactor) -> None:
    for number, item in enumerate(found, 1):
        with st.expander(f"{number}. {plain(item.chunk.label)}"):
            st.text(redactor.text(item.text))
