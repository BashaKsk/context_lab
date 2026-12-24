"""What a graph run needs from its session, passed through LangGraph's runtime context."""

import threading
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.runtime import Runtime

from src.context_engineering.base import Workbench
from src.context_engineering.engine import ContextEngine
from src.events.emitter import EventEmitter, RunCancelled
from src.events.model_calls import ModelCaller
from src.events.snapshots import SnapshotStore
from src.graphs.board import RunBoard
from src.memory.service import MemoryService
from src.rag.knowledge import Corpus
from src.rag.models import LocalModels
from src.schemas.agents import RunOptions
from src.schemas.engineering import CompactionRecord
from src.scratchpad.store import Scratchpad
from src.tools.codebase import CodeBase
from src.tools.gmail import GmailReader
from src.tools.web import TavilySearch


@dataclass(frozen=True)
class RoleModel:
    name: str
    model: BaseChatModel
    is_demo: bool


@dataclass(frozen=True)
class RunContext:
    run_id: str
    session_id: str
    conversation_id: str
    main: RoleModel  # writes the answer
    worker: RoleModel  # the same model with thinking off, for agents that use tools
    utility: RoleModel  # small helper steps
    options: RunOptions
    board: RunBoard
    snapshots: SnapshotStore
    cancelled: threading.Event
    corpus: Corpus
    local_models: LocalModels
    memory: MemoryService
    scratchpad: Scratchpad
    code: CodeBase
    web: TavilySearch | None = None
    mail: GmailReader | None = None  # set while the user is signed in
    records: dict[str, list[CompactionRecord]] = field(default_factory=dict)

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise RunCancelled

    def role(self, name: str) -> RoleModel:
        return {"main": self.main, "worker": self.worker, "utility": self.utility}[name]

    def caller(self, emitter: EventEmitter, role: str) -> ModelCaller:
        chosen = self.role(role)
        return ModelCaller(
            chosen.model,
            name=chosen.name,
            role=role,
            is_demo=chosen.is_demo,
            emitter=emitter,
            snapshots=self.snapshots,
            cancelled=self.cancelled,
            on_usage=self.board.spend,
        )

    def engine(self, emitter: EventEmitter, question: str, area: str) -> ContextEngine:
        bench = Workbench(
            question=question,
            settings=self.options.context,
            scratchpad=self.scratchpad,
            area=area,
            embedder=self.local_models.embedder(),
            caller=None if self.utility.is_demo else self.caller(emitter, "utility"),
            records=self.records,
        )
        return ContextEngine(bench, emitter, self.snapshots)


def emitter_for(runtime: Runtime[RunContext], agent_name: str, task_id: str | None = None) -> EventEmitter:
    return EventEmitter(
        lambda event: runtime.stream_writer({"event": event}),
        run_id=runtime.context.run_id,
        session_id=runtime.context.session_id,
        agent_name=agent_name,
        task_id=task_id,
    )
