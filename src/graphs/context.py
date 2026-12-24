"""What a graph run needs from its session, passed through LangGraph's runtime context."""

import threading
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.runtime import Runtime

from src.events.emitter import EventEmitter, RunCancelled
from src.events.model_calls import ModelCaller
from src.events.snapshots import SnapshotStore
from src.rag.knowledge import Corpus
from src.rag.models import LocalModels
from src.schemas.rag import SearchSettings


@dataclass(frozen=True)
class RoleModel:
    name: str
    model: BaseChatModel
    is_demo: bool


@dataclass(frozen=True)
class RunContext:
    run_id: str
    session_id: str
    main: RoleModel
    utility: RoleModel
    snapshots: SnapshotStore
    cancelled: threading.Event
    corpus: Corpus
    local_models: LocalModels
    search: SearchSettings | None = None  # None means documents are not used

    def check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise RunCancelled


def emitter_for(runtime: Runtime[RunContext], agent_name: str) -> EventEmitter:
    return EventEmitter(
        lambda event: runtime.stream_writer({"event": event}),
        run_id=runtime.context.run_id,
        session_id=runtime.context.session_id,
        agent_name=agent_name,
    )


def caller_for(runtime: Runtime[RunContext], emitter: EventEmitter, role: str) -> ModelCaller:
    context = runtime.context
    chosen = context.main if role == "main" else context.utility
    return ModelCaller(
        chosen.model,
        name=chosen.name,
        role=role,
        is_demo=chosen.is_demo,
        emitter=emitter,
        snapshots=context.snapshots,
        cancelled=context.cancelled,
    )
