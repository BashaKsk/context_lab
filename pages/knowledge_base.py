import threading

import streamlit as st
from pydantic import ValidationError

from src.config.models import ModelConfigError, build_model, missing_key
from src.events.emitter import EventEmitter
from src.events.log import EventLog
from src.events.model_calls import ModelCaller
from src.rag.knowledge import KnowledgeLimitError
from src.rag.models import EMBEDDING_INPUT_TOKENS
from src.rag.pipeline import RetrievalPipeline
from src.schemas.rag import (
    ADVANCED,
    Chunk,
    ChunkingOptions,
    ChunkingStrategy,
    IndexKind,
    SearchFilter,
    SearchSettings,
)
from src.ui.components.documents import answer_mode, local_model_notice, upload_documents
from src.ui.components.layout import detail_header, live
from src.ui.components.search_results import render_passages, render_ranks, render_stages
from src.ui.state import get_local_models, get_session, get_settings, selected_model

STRATEGIES = {
    ChunkingStrategy.FIXED: ("Fixed size", "Cuts every so many characters, even mid-sentence."),
    ChunkingStrategy.RECURSIVE: ("Recursive", "Cuts at paragraphs first, then lines, then sentences."),
    ChunkingStrategy.SEMANTIC: ("Semantic", "Cuts where the meaning changes. Needs the embedding model."),
    ChunkingStrategy.PARENT_CHILD: (
        "Parent-child",
        "Searches small pieces, answers from the text around them.",
    ),
}
INDEXES = {
    IndexKind.FLAT: ("FLAT", "Compares with every vector. Exact, and fast at this size."),
    IndexKind.HNSW: ("HNSW", "Walks a graph of neighbours. Fast on large sets, may miss a few."),
    IndexKind.IVF_FLAT: (
        "IVFFlat",
        "Groups vectors and searches the nearest groups. Needs 156 or more chunks.",
    ),
}
STEPS = {
    "rewrite": "Rewrite the question (AI)",
    "decompose": "Split the question (AI)",
    "multi_query": "More wordings (AI)",
    "hyde": "Invented passage, HyDE (AI)",
    "dense": "Vector search",
    "bm25": "Keyword search, BM25",
    "rerank": "Rerank",
    "grade": "Grade the results (AI)",
    "dynamic_top_k": "Choose how many to keep",
    "compress": "Shorten the passages",
}
RESULT = "retrieval_test_result"
NEVER = threading.Event()  # a test search has no Stop button

settings = get_settings()
session = get_session(settings)
models = get_local_models(settings)
knowledge = session.knowledge


def documents_tab() -> None:
    corpus = knowledge.corpus
    left, right = st.columns(2, gap="large")
    with left:
        upload_documents(session, "retrieval")
        for document in corpus.documents:
            with st.container(border=True, horizontal=True, vertical_alignment="center"):
                pages = f", {document.pages} pages" if document.pages else ""
                count = sum(chunk.document_id == document.id for chunk in corpus.chunks)
                size = max(1, document.size_bytes // 1000)
                st.text(f"{document.name}\n{size:,} KB{pages}, {count} chunks", width="stretch")
                if st.button("Remove", key=f"remove_{document.id}"):
                    knowledge.remove(document.id)
                    st.rerun()
        if session.code.files:
            with st.container(border=True, horizontal=True, vertical_alignment="center"):
                st.text(f"{len(session.code.files):,} source files for the coding agent", width="stretch")
                if st.button("Remove", key="remove_code"):
                    session.code.clear()
                    st.rerun()
    with right:
        local_model_notice(session, models)
        answer_mode(session, "retrieval_mode")
        index_form()


def index_form() -> None:
    with st.form("index_settings"):
        st.markdown("**How documents are cut and indexed**")
        strategies, kinds = list(STRATEGIES), list(INDEXES)
        strategy = st.selectbox(
            "Chunking",
            strategies,
            index=strategies.index(knowledge.options.strategy),
            format_func=lambda item: f"{STRATEGIES[item][0]}: {STRATEGIES[item][1]}",
        )
        a, b, c = st.columns(3)
        size = a.number_input("Chunk size (characters)", 200, 8000, knowledge.options.size, step=100)
        overlap = b.number_input("Overlap", 0, 4000, knowledge.options.overlap, step=50)
        parent = c.number_input("Parent size", 400, 20000, knowledge.options.parent_size, step=200)
        kind = st.selectbox(
            "Vector index",
            kinds,
            index=kinds.index(knowledge.index_kind),
            format_func=lambda item: f"{INDEXES[item][0]}: {INDEXES[item][1]}",
        )
        if st.form_submit_button("Apply"):
            try:
                options = ChunkingOptions(strategy=strategy, size=size, overlap=overlap, parent_size=parent)
                with st.spinner("Rebuilding…"):
                    knowledge.configure(options, kind)
            except ValidationError as error:
                st.error(error.errors()[0]["msg"].removeprefix("Value error, "))
            except KnowledgeLimitError as error:
                st.error(str(error))
            else:
                st.rerun()
    report = knowledge.corpus.report
    if report and report.used:
        lists = f" with {report.lists} groups" if report.lists else ""
        st.caption(f"In use: {INDEXES[report.used][0]}{lists}, {report.vectors:,} vectors.")
    if report and report.note:
        st.info(report.note)


def chunks_tab() -> None:
    documents = {document.id: document for document in knowledge.corpus.documents}
    if not documents:
        st.info("Add a document first.")
        return
    a, b = st.columns(2)
    chosen = a.selectbox("Document", list(documents), format_func=lambda item: documents[item].name)
    available = [
        item for item in STRATEGIES if item is not ChunkingStrategy.SEMANTIC or models.embedder() is not None
    ]
    strategy = b.selectbox(
        "Cut it with",
        available,
        index=available.index(knowledge.options.strategy),
        format_func=lambda item: STRATEGIES[item][0],
        help="Only a preview. The Documents tab decides what is used for search.",
    )
    pieces: dict[ChunkingStrategy, list[Chunk]] = {}
    for item in available:
        options = knowledge.options.model_copy(update={"strategy": item})
        pieces[item] = knowledge.preview(documents[chosen], options)
    st.dataframe(
        [
            {
                "Strategy": STRATEGIES[item][0],
                "Chunks": len(chunks),
                "Average size": round(sum(len(chunk.text) for chunk in chunks) / len(chunks)),
                "Smallest": min(len(chunk.text) for chunk in chunks),
                "Largest": max(len(chunk.text) for chunk in chunks),
                "What it does": STRATEGIES[item][1],
            }
            for item, chunks in pieces.items()
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("Sizes are in characters.")
    chunks = pieces[strategy]
    too_long = sum(chunk.tokens.value > EMBEDDING_INPUT_TOKENS for chunk in chunks)
    if too_long:
        st.warning(
            f"{too_long} chunks are longer than about {EMBEDDING_INPUT_TOKENS} tokens. "
            "Vector search ignores the text past that point."
        )
    table, detail = st.columns(2, gap="large")
    with table:
        picked = st.dataframe(
            [
                {
                    "#": chunk.ordinal + 1,
                    **({"Page": chunk.page} if chunk.page is not None else {}),
                    "Heading": " › ".join(chunk.heading_path[-2:]) or None,
                    "Tokens": str(chunk.tokens),
                    "Starts with": session.redactor.text(chunk.text[:80]),
                }
                for chunk in chunks
            ],
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key=f"chunks_{chosen}_{strategy}",
        )
    with detail:
        rows = picked.selection.rows
        chunk = chunks[rows[0] if rows else 0]
        st.markdown(f"**Chunk {chunk.ordinal + 1}**")
        st.caption(f"{chunk.label}. Starts at character {chunk.start:,}. ID {chunk.id}.")
        with st.container(border=True):
            st.text(session.redactor.text(chunk.text))
        st.caption("Select a row to read another chunk.")


def tester_tab() -> None:
    corpus = knowledge.corpus
    if not corpus.chunks:
        st.info("Add a document first.")
        return
    options, results = st.columns([2, 3], gap="large")
    names = {document.id: document.name for document in corpus.documents}
    with options, st.form("search_test"):
        question = st.text_input("Search for")
        start = session.search or ADVANCED
        steps = {
            name: st.checkbox(label, getattr(start, name) and "(AI)" not in label)
            for name, label in STEPS.items()
        }
        st.caption("Steps marked AI call the model chosen in the workspace, which costs a little.")
        only = st.multiselect("Only in these documents", list(names), format_func=names.get)
        a, b, c = st.columns(3)
        top_k = a.number_input("Fixed top-K", 1, 12, start.top_k)
        first = b.number_input("From page", 1, value=None, help="PDFs only")
        last = c.number_input("To page", 1, value=None, help="PDFs only")
        search_clicked = st.form_submit_button("Search", type="primary")
        use_clicked = st.form_submit_button("Use these steps in the chat")
    if search_clicked or use_clicked:
        try:
            limit = SearchFilter(document_ids=tuple(only), page_from=first, page_to=last)
            chosen = SearchSettings(**steps, top_k=top_k, filter=limit)
        except ValidationError as error:
            options.error(error.errors()[0]["msg"].removeprefix("Value error, "))
        else:
            if use_clicked:
                session.search, session.use_agents = chosen, False
                options.success("The chat now searches this way.")
            elif question.strip():
                st.session_state[RESULT] = run_test(question.strip(), chosen)
    with results:
        if RESULT in st.session_state:
            asked, found, events = st.session_state[RESULT]
            st.markdown("**Results for**")
            st.text(asked)
            render_ranks(found)
            st.markdown("**Step by step**")
            render_stages(events)
            if found:
                st.markdown("**The passages**")
                render_passages(found, session.redactor)
        else:
            st.caption("Results show the rank each step gave to every passage.")


def run_test(question: str, chosen: SearchSettings):
    """Search on its own, without a chat run. Its events stay out of the timeline."""
    log = EventLog(session.redactor)
    emitter = EventEmitter(log.append, run_id="test", session_id=session.session_id, agent_name="tester")
    caller = None
    name = selected_model(settings)
    try:
        if missing_key(name, settings) is None:
            caller = ModelCaller(
                build_model(name, settings, thinking="none"),
                name=name,
                role="utility",
                is_demo=name.startswith("demo:"),
                emitter=emitter,
                snapshots=session.snapshots,
                cancelled=NEVER,
            )
    except ModelConfigError as error:
        st.warning(str(error))
    with st.spinner("Searching…"):
        found = RetrievalPipeline(knowledge.corpus, models, chosen, emitter, caller).run(question)
    return question, found, log.events()


def latest_run_tab() -> None:
    runs = session.runs.runs(session.conversation_id)
    if not runs:
        st.info("Ask something in the workspace first.")
        return
    run = runs[-1]
    st.text(run.question)
    events, passages = st.columns(2, gap="large")
    with events:
        st.markdown("**What each step did**")
        render_stages(session.events.events(run.run_id))
    with passages:
        st.markdown("**Passages sent to the model**")
        if run.sources:
            found = [source.found for source in run.sources if source.found]
            render_ranks(found)
            render_passages(found, session.redactor)
        else:
            st.caption("None in this run.")


detail_header("Retrieval", "Your documents, how they are cut, and how search finds the right part.")
documents, chunks, tester, latest = st.tabs(["Documents", "Chunks", "Search tester", "Latest run"])
with documents:
    documents_tab()
with chunks:
    chunks_tab()
with tester:
    tester_tab()
with latest:
    live(latest_run_tab, session, settings)
