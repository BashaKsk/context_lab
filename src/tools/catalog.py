"""The tools themselves. Each returns text for the model. None of them can write, send or run anything."""

from typing import Annotated, Literal

from src.context_engineering.record import record_change
from src.context_engineering.window import make_block
from src.events.models import PatternName
from src.graphs.context import RunContext
from src.rag.evidence import source_block
from src.rag.pipeline import RetrievalPipeline
from src.schemas.context import ContextCategory
from src.schemas.rag import Chunk, RetrievalStage, RetrievedChunk, SearchFilter, SearchSettings
from src.scratchpad.store import PAGE_CHARACTERS
from src.tools.codebase import CodeError, CodePiece, download_repository, repository_name
from src.tools.gmail import EMAIL_CHARACTERS, PREVIEW_CHARACTERS, Email, MailError, email_id
from src.tools.registry import ToolKit, ToolRegistry, ToolSpec
from src.tools.web import SearchError

SEARCH_ROUNDS = 3
ALL_AGENTS = ("documents", "code", "web", "email")


# Documents


def _search_documents(kit: ToolKit):
    context, board = kit.context, kit.context.board

    def search_documents(
        query: Annotated[str, "What to look for, as a complete question or phrase"],
        strategy: Annotated[
            Literal["hybrid", "meaning", "keywords"],
            "hybrid suits most questions. keywords suits exact names and codes. meaning suits vague questions",
        ] = "hybrid",
        split_question: Annotated[bool, "True when the question has several separate parts"] = False,
        document_names: Annotated[list[str] | None, "Search only these documents"] = None,
    ) -> str:
        number = board.next(f"{kit.brief.id}:searches")
        if number > SEARCH_ROUNDS:
            return f"The limit of {SEARCH_ROUNDS} searches is reached. Answer with what you have and name the gaps."
        wanted = {document.name: document.id for document in context.corpus.documents}
        ids = tuple(wanted[name] for name in document_names or [] if name in wanted)
        if document_names and not ids:
            return f"No document has that name. The documents are: {', '.join(wanted)}."
        settings = SearchSettings(
            decompose=split_question,
            dense=strategy != "keywords",
            bm25=strategy != "meaning",
            rerank=True,
            grade=True,
            dynamic_top_k=True,
            filter=SearchFilter(document_ids=ids),
        )
        emitter = kit.emitter.within(f"search{number}")
        found = RetrievalPipeline(
            context.corpus,
            context.local_models,
            settings,
            emitter,
            context.caller(emitter, "utility"),
            context.check_cancelled,
        ).run(query)
        left = SEARCH_ROUNDS - number
        advice = (
            f"You have {left} searches left. Try other words, another strategy, or split the question."
            if left
            else "No searches are left. Answer with what you have and name the gaps."
        )
        if not found:
            return f"Nothing relevant was found for this query. {advice}"
        grades = [item.score(RetrievalStage.GRADE) for item in found]
        strong = sum(grade is None or grade.score >= 1 for grade in grades)
        sources = [board.add_source("document", item.chunk.label, item.text, found=item) for item in found]
        text = "\n\n".join(source_block(source).content for source in sources)
        if strong:
            return f"{strong} of {len(found)} passages were judged relevant.\n\n{text}"
        return f"Only weak matches: no passage was judged fully relevant. {advice}\n\n{text}"

    return search_documents


def _surrounding_text(kit: ToolKit):
    def get_surrounding_text(source_id: Annotated[str, "A source id from a search, such as S3"]) -> str:
        source = next(iter(kit.context.board.sources([source_id.strip("[] ")])), None)
        if source is None or source.found is None:
            return "There is no document source with that id."
        chunk = source.found.chunk
        near = [
            item
            for item in kit.context.corpus.chunks
            if item.document_id == chunk.document_id and abs(item.ordinal - chunk.ordinal) <= 1
        ]
        added = [
            kit.context.board.add_source("document", item.label, item.text, found=_plain(item))
            for item in near
        ]
        return "\n\n".join(source_block(item).content for item in added)

    return get_surrounding_text


def _plain(chunk: Chunk) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, text=chunk.text)


def _list_documents(kit: ToolKit):
    def list_documents() -> str:
        corpus = kit.context.corpus
        return "\n".join(
            f"- {document.name}: {document.media_type}, "
            f"{sum(chunk.document_id == document.id for chunk in corpus.chunks)} passages"
            for document in corpus.documents
        )

    return list_documents


# Code


def _code_sources(kit: ToolKit, pieces: list[CodePiece]) -> str:
    sources = [kit.context.board.add_source("code", piece.label, piece.text) for piece in pieces]
    return "\n\n".join(source_block(source).content for source in sources)


def _list_files(kit: ToolKit):
    def list_files(contains: Annotated[str, "Only paths containing this text. Empty for all"] = "") -> str:
        paths = [path for path in kit.context.code.files if contains.lower() in path.lower()]
        shown = "\n".join(sorted(paths)[:200])
        return (
            f"{len(paths)} files:\n{shown}"
            if paths
            else "No files match. Load a repository if there are none."
        )

    return list_files


def _grep_code(kit: ToolKit):
    def grep_code(text: Annotated[str, "The exact text to find, ignoring case. Not a pattern"]) -> str:
        return _code_sources(kit, kit.context.code.grep(text)) or "That text appears nowhere in the code."

    return grep_code


def _search_code(kit: ToolKit):
    def search_code(query: Annotated[str, "What the code should do, or the names it may use"]) -> str:
        return _code_sources(kit, kit.context.code.search(query)) or "No code matches those words."

    return search_code


def _read_lines(kit: ToolKit):
    def read_lines(
        path: Annotated[str, "The path exactly as listed"],
        first: Annotated[int, "First line, starting at 1"],
        last: Annotated[int, "Last line. At most 200 lines are returned"],
    ) -> str:
        return _code_sources(kit, [kit.context.code.read(path, first, last)])

    return read_lines


def _load_repository(kit: ToolKit):
    def load_github_repo(repository: Annotated[str, "owner/name of a public repository"]) -> str:
        files = download_repository(repository)
        kit.context.code.add(files)
        return f"Loaded {len(files)} files from {repository_name(repository)}. Use search_code or grep_code."

    return load_github_repo


# Web


def _web_search(kit: ToolKit):
    def web_search(query: Annotated[str, "A short web search. Do not include private details"]) -> str:
        results = kit.context.web.search(query)
        if not results:
            return "The search found nothing. Try other words once, then report the gap."
        sources = [
            kit.context.board.add_source(
                "web",
                f"{item.title} ({item.domain}{f', {item.date}' if item.date else ''})",
                item.text,
                url=item.url,
            )
            for item in results
        ]
        sites = len({item.domain for item in results})
        note = f"{len(results)} results from {sites} different sites."
        if sites < 2:
            note += " Only one site: mark claims from it as single source."
        return note + "\n\n" + "\n\n".join(source_block(source).content for source in sources)

    return web_search


# Email


def _email_source(kit: ToolKit, email: Email, limit: int, note: str) -> str:
    text = email.text[:limit] + (" […]" if len(email.text) > limit else "")
    label = f"{email.label}{note}"
    source = kit.context.board.add_source("email", label, text or "This email has no text.", url=email.url)
    return source_block(source).content


def _search_email(kit: ToolKit):
    def search_email(
        query: Annotated[
            str, "Gmail search words, such as: from:anna subject:invoice newer_than:7d is:unread"
        ],
    ) -> str:
        found = kit.context.mail.search(query)
        if not found:
            return "No email matches. Try fewer or other words once, then report the gap."
        texts = [_email_source(kit, email, PREVIEW_CHARACTERS, "") for email in found]
        return f"{len(found)} emails, newest first. Long ones are cut.\n\n" + "\n\n".join(texts)

    return search_email


def _read_email(kit: ToolKit):
    def read_email(source_id: Annotated[str, "A source id from search_email, such as S3"]) -> str:
        source = next(iter(kit.context.board.sources([source_id.strip("[] ")])), None)
        message = email_id(source.url) if source and source.kind == "email" else None
        if message is None:
            return "There is no email with that id. Use search_email first."
        return _email_source(kit, kit.context.mail.read(message), EMAIL_CHARACTERS, ", full text")

    return read_email


# Scratchpad and tools


def _read_scratchpad(kit: ToolKit):
    context = kit.context

    def read_scratchpad(
        ref: Annotated[str, "A reference such as sp://t1/3f9a12bc"],
        page: Annotated[int, "Long entries have several pages, starting at 1"] = 1,
    ) -> str:
        entry = context.scratchpad.get(ref, [f"{context.run_id}-{kit.brief.id}"])
        if entry is None:
            return "Nothing is saved under that reference."
        pages = max(1, -(-len(entry.content) // PAGE_CHARACTERS))
        page = min(max(1, page), pages)
        text = entry.content[(page - 1) * PAGE_CHARACTERS : page * PAGE_CHARACTERS]
        stub = make_block(
            "stub", ContextCategory.TOOL_OUTPUTS, f"Reference to {entry.label}", entry.ref, entry.trust
        )
        restored = make_block("restored", ContextCategory.TOOL_OUTPUTS, entry.label, text, entry.trust)
        record_change(
            kit.emitter.within(f"restore{context.board.next('restores')}"),
            context.snapshots,
            PatternName.RESTORATION,
            [stub],
            [stub, restored],
            f"Brought back page {page} of {pages} of {entry.label}.",
            refs=[entry.ref],
        )
        return f"Page {page} of {pages}:\n{text}"

    return read_scratchpad


def _list_scratchpad(kit: ToolKit):
    def list_scratchpad() -> str:
        entries = kit.context.scratchpad.entries([f"{kit.context.run_id}-{kit.brief.id}"])
        return (
            "\n".join(f"- {item.ref}: {item.label}, {item.tokens} tokens" for item in entries)
            or "It is empty."
        )

    return list_scratchpad


def _find_tools(kit: ToolKit):
    def find_tools(need: Annotated[str, "What you need to do"]) -> str:
        found = REGISTRY.find(need, kit.brief.agent, kit.context)
        offered = kit.context.board.offered.setdefault(kit.brief.id, set())
        added = [spec for spec in found if spec.name not in offered]
        offered.update(spec.name for spec in added)
        if not added:
            return "No other tool fits. Use the ones you have."
        return "You can now also use:\n" + "\n".join(f"- {spec.name}: {spec.description}" for spec in added)

    return find_tools


def _no_documents(context: RunContext) -> str | None:
    return None if context.corpus.chunks else "No documents are loaded"


def _no_web(context: RunContext) -> str | None:
    return None if context.web else "No search key is set"


def _no_mail(context: RunContext) -> str | None:
    return None if context.mail else "Gmail is not connected"


REGISTRY = ToolRegistry(
    [
        ToolSpec(
            "search_documents",
            "Search the user's documents and get the best passages with source ids. Use it for any question the "
            "documents might answer. Do not repeat the same query: change the words or the strategy instead.",
            _search_documents,
            ("documents",),
            unavailable=_no_documents,
        ),
        ToolSpec(
            "get_surrounding_text",
            "Read the passages just before and after a source you already found. Use it when a passage is cut off "
            "or refers to something above or below it. Not for finding new topics.",
            _surrounding_text,
            ("documents",),
            unavailable=_no_documents,
        ),
        ToolSpec(
            "list_documents",
            "List the user's documents by name. Use it when the question names a document or asks what is there. "
            "It does not show their contents.",
            _list_documents,
            ("documents",),
            unavailable=_no_documents,
        ),
        ToolSpec(
            "list_files",
            "List the loaded source files, optionally only paths containing some text. Use it first, to learn how "
            "the project is laid out. It does not show what is in the files.",
            _list_files,
            ("code",),
        ),
        ToolSpec(
            "grep_code",
            "Find every line that contains an exact piece of text, such as a function name. Use it when you know "
            "the name. For ideas rather than names, use search_code.",
            _grep_code,
            ("code",),
        ),
        ToolSpec(
            "search_code",
            "Find the parts of the code that fit a description, such as 'where passwords are checked'. Use it "
            "when you do not know the exact name.",
            _search_code,
            ("code",),
        ),
        ToolSpec(
            "read_lines",
            "Read a range of lines from one source file. Use it after a search, to see the whole function.",
            _read_lines,
            ("code",),
        ),
        ToolSpec(
            "load_github_repo",
            "Download a public GitHub repository so its code can be searched. Use it only when the task names a "
            "repository whose files are not loaded yet. The user is asked first.",
            _load_repository,
            ("code",),
            needs_approval="Downloads a public repository from GitHub into this app's memory.",
        ),
        ToolSpec(
            "web_search",
            "Search the web and get short extracts with their addresses. Use it for recent events and for facts "
            "that need outside confirmation. Look for two independent sites for each important claim.",
            _web_search,
            ("web",),
            needs_approval="Sends the search words to the Tavily search service.",
            ask_once=True,
            can_retry=True,
            unavailable=_no_web,
        ),
        ToolSpec(
            "search_email",
            "Search the user's Gmail and get the sender, date and first lines of up to 8 emails. Use it first for "
            "any question about their email.",
            _search_email,
            ("email",),
            can_retry=True,
            unavailable=_no_mail,
        ),
        ToolSpec(
            "read_email",
            "Read one whole email that search_email found. Use it when the first lines are not enough.",
            _read_email,
            ("email",),
            can_retry=True,
            unavailable=_no_mail,
        ),
        ToolSpec(
            "read_scratchpad",
            "Open a saved text by its reference, one page at a time. Use it when an earlier result was moved to "
            "the scratchpad and you need its details.",
            _read_scratchpad,
            ALL_AGENTS,
            always_offered=True,
        ),
        ToolSpec(
            "list_scratchpad",
            "List what is saved in your scratchpad, with references and sizes.",
            _list_scratchpad,
            ALL_AGENTS,
        ),
        ToolSpec(
            "find_tools",
            "Ask for more tools when none of yours can do what the task needs. Describe the need.",
            _find_tools,
            ALL_AGENTS,
            always_offered=True,
        ),
    ]
)
TOOL_PROBLEMS = (CodeError, SearchError, MailError)  # their messages are written to be read
