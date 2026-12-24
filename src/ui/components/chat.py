import re
from collections.abc import Sequence
from datetime import UTC, datetime

import streamlit as st

from src.events.models import Event
from src.events.redaction import Redactor
from src.graphs.runner import Run
from src.graphs.session import SessionContext
from src.rag.evidence import Source, check_citations
from src.ui.components.search_results import SHORT_NAME
from src.ui.components.timeline import plain
from src.ui.visualizations.agent_steps import steps_html, working_html

_IMAGE = re.compile(r"!(?=\[)")


def without_images(text: str) -> str:
    """Show images as links. A document could trick the model into an image address that leaks the chat,
    and a browser loads images without asking."""
    return _IMAGE.sub(r"\\!", text)


def render_chat(session: SessionContext) -> None:
    runs = session.runs.runs(session.conversation_id)
    if not runs:
        st.caption("Ask something below. The map lights up as each part runs.")
    for run in runs:
        with st.chat_message("user"):
            st.text(run.question)
        with st.chat_message("assistant"):
            _render_answer(run, session.events.events(run.run_id), session.redactor, newest=run is runs[-1])


def _render_answer(run: Run, events: Sequence[Event], redactor: Redactor, *, newest: bool) -> None:
    seconds = _seconds(run, events)
    if run.is_demo_model:
        st.caption("Offline demo model, not an AI")
    if run.text:
        st.markdown(without_images(run.text))
    if run.is_active:
        st.html(working_html(events, seconds))
        return  # the steps are shown once the answer is finished
    if run.status == "cancelled":
        st.caption("Stopped by you.")
    elif run.status == "failed":
        st.error(run.error or "The run failed.")
    elif run.sources:
        render_sources(run, redactor)
    if html := steps_html(events, run.started_at, seconds, is_open=newest):
        st.html(html)


def _seconds(run: Run, events: Sequence[Event]) -> float:
    ended = next((e for e in reversed(events) if e.kind == "run" and e.status != "started"), None)
    end = ended.timestamp if ended else datetime.now(UTC)
    return max(0.0, (end - run.started_at).total_seconds())


def render_sources(run: Run, redactor: Redactor) -> None:
    """One button per file or page, holding the passages the answer cites from it."""
    sources = {source.id: source for source in run.sources}
    cited, unknown = check_citations(run.text, sources)
    groups: dict[str, list[Source]] = {}
    for source_id in cited:
        groups.setdefault(_name(sources[source_id]), []).append(sources[source_id])
    if groups:
        with st.container(
            horizontal=True, gap="small", vertical_alignment="center", key=f"sources_{run.run_id}"
        ):
            st.caption("Sources", width="content")
            for name, items in groups.items():
                ids = ", ".join(item.id for item in items)
                with st.popover(
                    plain(f"{redactor.text(name)[:60]} ({ids})"), help="Read the passages behind the answer"
                ):
                    for item in items:
                        _render_passage(item, redactor)
    else:
        st.caption("The answer does not name a source.")
    if unknown:
        st.warning(f"The reply cites {', '.join(unknown)}, which it was never given. Do not trust that part.")


def _name(source: Source) -> str:
    if source.found:
        return source.found.chunk.document_name
    return source.label.rpartition(":")[0] or source.label if source.kind == "code" else source.label


def _render_passage(source: Source, redactor: Redactor) -> None:
    st.markdown(f"**{source.id}** :gray[{plain(redactor.text(source.label))}]")
    if source.url:
        st.link_button("Open the page", source.url)
    if source.kind == "code":
        st.code(redactor.text(source.text), language=None)
    else:
        st.text(redactor.text(source.text))
    scores = source.found.scores if source.found else ()
    ranks = [f"{SHORT_NAME[score.stage]} #{score.rank}" for score in scores if score.stage in SHORT_NAME]
    if ranks:
        st.caption("Ranked " + ", ".join(ranks))
