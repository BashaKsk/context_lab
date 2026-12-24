"""Runs a graph in a worker thread, so the page can rerun without stopping it.

Streamlit commands do not work in this thread, so nothing here may call them.
"""

import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, AnyMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt

from src.config.models import DEMO_MODEL, build_model, describe_error, missing_key
from src.config.settings import Settings
from src.events.emitter import EventEmitter, RunCancelled
from src.events.log import EventLog
from src.events.models import CheckpointEvent, RunEvent
from src.events.snapshots import SnapshotStore
from src.graphs.board import RunBoard
from src.graphs.chat import ANSWER_NODE, LAST_NODE
from src.graphs.context import RoleModel, RunContext
from src.memory.service import MemoryService
from src.rag.evidence import Source
from src.rag.knowledge import Corpus
from src.rag.models import LocalModels
from src.schemas.agents import Approval, Decision, RunOptions
from src.schemas.engineering import CompactionRecord
from src.scratchpad.store import Scratchpad
from src.tools.codebase import CodeBase
from src.tools.gmail import GmailReader
from src.tools.web import TavilySearch

logger = logging.getLogger(__name__)

RunStatus = Literal["running", "completed", "cancelled", "failed"]
STREAM_MODES = ["custom", "messages", "tools", "updates", "checkpoints"]


class RunInProgress(Exception):
    pass


@dataclass
class Run:
    run_id: str
    conversation_id: str
    question: str
    model_name: str
    status: RunStatus = "running"
    error: str | None = None
    sources: tuple[Source, ...] = ()
    approvals: tuple[Approval, ...] = ()  # actions waiting for the user
    decisions: dict[str, Decision] = field(default_factory=dict)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    cancel: threading.Event = field(default_factory=threading.Event)
    _parts: list[str] = field(default_factory=list)

    @property
    def is_demo_model(self) -> bool:
        return self.model_name == DEMO_MODEL

    @property
    def is_active(self) -> bool:
        return self.status == "running"

    @property
    def text(self) -> str:
        return "".join(self._parts)


class RunManager:
    """One active run per session."""

    def __init__(
        self,
        *,
        session_id: str,
        graph: CompiledStateGraph,
        events: EventLog,
        snapshots: SnapshotStore,
        local_models: LocalModels,
        memory: MemoryService,
        scratchpad: Scratchpad,
        code: CodeBase,
        model_factory: Callable[..., BaseChatModel] = build_model,
    ) -> None:
        self._session_id = session_id
        self._graph = graph
        self._events = events
        self._snapshots = snapshots
        self._local_models = local_models
        self._memory = memory
        self._scratchpad = scratchpad
        self._code = code
        self._records: dict[str, list[CompactionRecord]] = {}
        self._model_factory = model_factory
        self._runs: list[Run] = []
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> Run | None:
        with self._lock:
            return next((run for run in reversed(self._runs) if run.is_active), None)

    def runs(self, conversation_id: str) -> list[Run]:
        with self._lock:
            return [run for run in self._runs if run.conversation_id == conversation_id]

    def saved_messages(self, conversation_id: str) -> list[AnyMessage]:
        """Short-term memory: the messages LangGraph has saved for this chat."""
        config = {"configurable": {"thread_id": self._thread_id(conversation_id)}}
        return list(self._graph.get_state(config).values.get("messages", []))

    def load_history(self, conversation_id: str, messages: Sequence[AnyMessage]) -> None:
        """Start a chat as if these messages had already been exchanged. Used by the evaluation."""
        config = {"configurable": {"thread_id": self._thread_id(conversation_id)}}
        self._graph.update_state(config, {"messages": list(messages)}, as_node=LAST_NODE)

    def edges(self) -> list[tuple[str, str]]:
        """The compiled graph's own edges, for drawing."""
        return [(edge.source, edge.target) for edge in self._graph.get_graph().edges]

    def _thread_id(self, conversation_id: str) -> str:
        return f"{self._session_id}:{conversation_id}"

    def start(
        self,
        question: str,
        *,
        conversation_id: str,
        model_name: str,
        settings: Settings,
        corpus: Corpus | None = None,
        options: RunOptions | None = None,
        mail: GmailReader | None = None,
    ) -> Run:
        """Raises ModelConfigError before anything starts if the model cannot be built."""
        main = self._role(model_name, settings)
        helper = model_name if main.is_demo or missing_key(settings.utility_model, settings) else None
        utility = self._role(helper or settings.utility_model, settings, thinking="none")
        # DeepSeek needs its hidden reasoning sent back when tools are used. With thinking off there is none.
        worker = self._role(model_name, settings, thinking="none")
        run = Run(f"run_{uuid4().hex[:10]}", conversation_id, question, model_name)
        with self._lock:
            if any(existing.is_active for existing in self._runs):
                raise RunInProgress("Wait for the current answer, or stop it first.")
            self._runs.append(run)
        context = RunContext(
            run_id=run.run_id,
            session_id=self._session_id,
            conversation_id=conversation_id,
            main=main,
            worker=worker,
            utility=utility,
            options=options or RunOptions(),
            board=RunBoard(seconds=settings.run_seconds, tokens=settings.run_tokens),
            snapshots=self._snapshots,
            cancelled=run.cancel,
            corpus=corpus or Corpus(),
            local_models=self._local_models,
            memory=self._memory,
            scratchpad=self._scratchpad,
            code=self._code,
            web=TavilySearch(settings.tavily_api_key) if settings.tavily_api_key else None,
            mail=mail,
            records=self._records,
        )
        self._thread = threading.Thread(target=self._work, args=(run, context), name=run.run_id, daemon=True)
        self._thread.start()
        return run

    def _role(self, name: str, settings: Settings, **options) -> RoleModel:
        return RoleModel(name, self._model_factory(name, settings, **options), name == DEMO_MODEL)

    def cancel(self) -> None:
        if run := self.active:
            run.cancel.set()

    def decide(self, approval_id: str, decision: Decision) -> None:
        """The user's answer to a waiting action."""
        if run := self.active:
            run.decisions[approval_id] = decision

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _work(self, run: Run, context: RunContext) -> None:
        emitter = EventEmitter(
            self._events.append, run_id=run.run_id, session_id=self._session_id, agent_name="run"
        )
        status: RunStatus = "failed"
        try:
            with emitter.span(
                RunEvent, "run", question=run.question, model=run.model_name, is_demo_model=run.is_demo_model
            ) as span:
                try:
                    self._consume(run, context, emitter)
                    status = "completed"
                except RunCancelled:
                    status = "cancelled"
                except Exception as error:
                    run.error = describe_error(error)
                    # The provider's own message can contain request details, so only the type is logged.
                    logger.error("run %s failed: %s", run.run_id, type(error).__name__)
                span.finish(status, detail=run.error)
        finally:
            # Set last: the page stops polling once this is no longer "running".
            run.status = status

    def _consume(self, run: Run, context: RunContext, emitter: EventEmitter) -> None:
        """Stream until the graph ends. When it pauses for an approval, wait and then resume it."""
        config = {
            "configurable": {"thread_id": self._thread_id(run.conversation_id)},
            "recursion_limit": 120,  # room for every loop back
        }
        work: dict | Command = {"messages": [HumanMessage(run.question)]}
        while True:
            self._stream(work, config, run, context, emitter)
            waiting = self._graph.get_state(config).interrupts
            if not waiting:
                if not run.text:  # a model that does not stream sends no words on the way
                    run._parts.append(self.saved_messages(run.conversation_id)[-1].text)
                return
            work = Command(resume=self._ask_user(run, waiting, context))

    def _ask_user(self, run: Run, waiting: Sequence[Interrupt], context: RunContext) -> dict[str, dict]:
        started = time.monotonic()
        run.approvals = tuple(Approval(id=item.id, **item.value) for item in waiting)
        try:
            while any(item.id not in run.decisions for item in waiting):
                if run.cancel.wait(0.1):
                    raise RunCancelled
        finally:
            run.approvals = ()
            context.board.pause(time.monotonic() - started)
        return {item.id: run.decisions.pop(item.id).model_dump() for item in waiting}

    def _stream(self, work, config: dict, run: Run, context: RunContext, emitter: EventEmitter) -> None:
        parts = self._graph.stream(
            work,
            config,
            context=context,
            stream_mode=STREAM_MODES,
            subgraphs=True,
            version="v2",
        )
        for part in parts:
            if part["type"] == "custom" and "event" in part["data"]:
                event = part["data"]["event"]
                namespace = tuple(part["ns"])
                # Parallel subgraphs can reach the same step, so the namespace is part of the key.
                key = "|".join([*namespace, event.dedupe_key])
                self._events.append(event.model_copy(update={"namespace": namespace, "dedupe_key": key}))
            elif part["type"] == "custom" and "sources" in part["data"]:
                run.sources = tuple(part["data"]["sources"])
            elif part["type"] == "messages":
                token, metadata = part["data"]
                # Helper calls stream too, but only the answer belongs in the chat.
                is_answer = metadata.get("langgraph_node") == ANSWER_NODE
                if is_answer and isinstance(token, AIMessageChunk) and token.text:
                    run._parts.append(token.text)
            elif part["type"] == "checkpoints" and not part["ns"]:
                emitter.point(
                    CheckpointEvent,
                    f"checkpoint_{context.board.next('checkpoints')}",
                    status="completed",
                    message_count=len(part["data"]["values"].get("messages", [])),
                )
