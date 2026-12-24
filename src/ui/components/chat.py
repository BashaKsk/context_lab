import re
from collections.abc import Sequence

import streamlit as st

from src.events.redaction import Redactor
from src.graphs.runner import Run
from src.rag.evidence import check_citations
from src.ui.components.search_results import SHORT_NAME

_IMAGE = re.compile(r"!(?=\[)")


def without_images(text: str) -> str:
    """Show images as links. A document could trick the model into an image address that leaks the chat,
    and a browser loads images without asking."""
    return _IMAGE.sub(r"\\!", text)


def render_chat(runs: Sequence[Run], redactor: Redactor) -> None:
    if not runs:
        st.caption("Ask something below. The map lights up as each part runs.")
    for run in runs:
        with st.chat_message("user"):
            st.text(run.question)
        with st.chat_message("assistant"):
            if run.is_demo_model:
                st.caption("Offline demo model, not an AI")
            if run.text:
                st.markdown(without_images(run.text))
            elif run.is_active:
                st.caption("Working on it…")
            if run.status == "cancelled":
                st.caption("Stopped by you.")
            elif run.status == "failed":
                st.error(run.error or "The run failed.")
            elif run.status == "completed" and run.sources:
                render_sources(run, redactor)


def render_sources(run: Run, redactor: Redactor) -> None:
    sources = {source.id: source for source in run.sources}
    cited, unknown = check_citations(run.text, sources)
    if cited:
        st.caption("Sources. Click one to read the passage behind the answer.")
    with st.container(horizontal=True, gap="small"):
        for source_id in cited:
            source = sources[source_id]
            with st.popover(source_id, help=source.label):
                st.markdown(
                    {"document": "**Source passage**", "code": "**Source code**", "web": "**Web page**"}[
                        source.kind
                    ]
                )
                st.caption(source.label)
                if source.url:
                    st.link_button("Open the page", source.url)
                if source.kind == "code":
                    st.code(redactor.text(source.text), language=None)
                else:
                    st.text(redactor.text(source.text))
                scores = source.found.scores if source.found else ()
                ranks = [
                    f"{SHORT_NAME[score.stage]} #{score.rank}"
                    for score in scores
                    if score.stage in SHORT_NAME
                ]
                if ranks:
                    st.caption("Ranked " + ", ".join(ranks))
    if not cited:
        st.caption(f"{len(sources)} passages were sent, but the reply does not cite any.")
    elif len(cited) < len(sources):
        st.caption(f"{len(cited)} of the {len(sources)} passages sent were cited.")
    if unknown:
        st.warning(f"The reply cites {', '.join(unknown)}, which it was never given. Do not trust that part.")
