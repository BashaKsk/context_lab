"""Adding documents, downloading the local models, and choosing how the chat searches."""

from pathlib import Path

import streamlit as st

from src.config.settings import PROJECT_ROOT
from src.graphs.session import SessionContext
from src.rag.ingestion import DocumentError, parse_document
from src.rag.knowledge import KnowledgeLimitError
from src.rag.models import LocalModels
from src.schemas.rag import PROFILES
from src.tools.codebase import CODE_SUFFIXES, CodeError
from src.ui.components.operations import context_settings_form

_MESSAGES = "documents_messages"
_UPLOADS = "documents_uploads"
AGENTS = "Agents"
OFF = "No search"
CUSTOM = "Custom"


def upload_documents(session: SessionContext, place: str) -> None:
    """`place` keeps the widgets apart when this is shown on more than one page."""
    for kind, text in st.session_state.pop(_MESSAGES, []):
        (st.error if kind == "error" else st.success)(text)
    # A new key empties the box after each upload.
    number = st.session_state.get(_UPLOADS, 0)
    files = st.file_uploader(
        "Add documents or source code",
        type=["pdf", "md", "markdown", "txt", *(suffix[1:] for suffix in CODE_SUFFIXES)],
        accept_multiple_files=True,
        key=f"upload_{place}_{number}",
    )
    if files:
        _add(session, [(file.name, file.getvalue()) for file in files])
    if not session.knowledge.corpus.documents and st.button(
        "Try it with ContextLab's own design docs", key=f"sample_{place}", icon=":material/description:"
    ):
        paths = sorted(Path(PROJECT_ROOT / "docs").glob("*.md"))
        _add(session, [(path.name, path.read_bytes()) for path in paths])
    st.caption("Files stay in this app's memory and are gone when it restarts.")


def _add(session: SessionContext, files: list[tuple[str, bytes]]) -> None:
    messages, documents = [], []
    for name, data in files:
        if name.lower().endswith(CODE_SUFFIXES):
            try:
                session.code.add_upload(name, data)
            except CodeError as error:
                messages.append(("error", str(error)))
            else:
                messages.append(("success", f"{name} is ready for the coding agent."))
            continue
        try:
            document = parse_document(name, data)
        except DocumentError as error:
            messages.append(("error", str(error)))
            continue
        documents.append(document)
        messages += [("success", f"{document.name}: {note}") for note in document.notes]
    try:
        with st.spinner("Preparing for search…"):
            session.knowledge.add(documents)
    except KnowledgeLimitError as error:
        messages.append(("error", str(error)))
    else:
        if documents:
            noun = "document" if len(documents) == 1 else "documents"
            messages.append(("success", f"Added {len(documents)} {noun}."))
    st.session_state[_MESSAGES] = messages
    st.session_state[_UPLOADS] = st.session_state.get(_UPLOADS, 0) + 1
    st.rerun()


def local_model_notice(session: SessionContext, models: LocalModels) -> None:
    missing = models.missing
    if not missing:
        return
    size = sum(model.megabytes for model in missing)
    with st.container(border=True):
        st.markdown("**Vector search is off until you download its models**")
        lines = [f"- `{model.name}` ({model.megabytes} MB) {model.purpose}" for model in missing]
        st.markdown("\n".join(lines))
        st.caption(
            f"About {size} MB, once, from huggingface.co. They run on this computer, so your documents are "
            "not sent anywhere. Keyword search works without them."
        )
        if st.button(f"Download {size} MB", icon=":material/download:"):
            try:
                with st.spinner("Downloading. This can take a few minutes…"):
                    for model in missing:
                        models.download(model)
                    session.knowledge.refresh()
            except Exception as error:  # network, disk or a changed repository: nothing here is ours to fix
                st.error(f"The download did not finish ({type(error).__name__}). Try again.")
            else:
                st.rerun()


def answer_mode(session: SessionContext, key: str) -> None:
    """Agents, or one fixed search. The fixed search also runs when agents cannot."""
    fixed = {**PROFILES, OFF: None}
    current = AGENTS if session.use_agents else next(
        (name for name, value in fixed.items() if value == session.search), CUSTOM
    )  # fmt: skip
    options = [AGENTS, *fixed, *([CUSTOM] if current == CUSTOM else [])]
    choice = st.segmented_control(
        "How questions are answered", options, default=current, key=f"{key}_{current}"
    )
    if choice is not None and choice != current:
        session.use_agents = choice == AGENTS
        if choice in fixed:
            session.search = fixed[choice]
        st.rerun()
    st.caption(
        {
            AGENTS: "A planner splits the work, workers search on their own, and a verifier checks the result.",
            OFF: "Straight to the model. Your documents are ignored.",
            "Vanilla": "One search by meaning, always the top 4 passages.",
            "Advanced": "Better question, two kinds of search, reranking, then only the useful sentences.",
            CUSTOM: "Your own choice of steps, set in the search tester.",
        }[current]
    )


def documents_button(session: SessionContext) -> None:
    count = len(session.knowledge.corpus.documents) + len(session.code.files)
    with st.popover(f"Files ({count})", icon=":material/library_books:", width="stretch"):
        upload_documents(session, "workspace")
        st.page_link("pages/knowledge_base.py", label="Open the Retrieval page")


def settings_button(session: SessionContext) -> None:
    with st.popover("Settings", icon=":material/tune:", width="stretch"):
        answer_mode(session, "workspace_mode")
        session.use_memory = st.toggle("Remember things between chats", session.use_memory, key="use_memory")
        context_settings_form(session)
