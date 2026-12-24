"""What the supervisor and its agents hand to each other."""

from typing import Any, Literal

from src.schemas.context import Frozen
from src.schemas.engineering import ContextSettings
from src.schemas.rag import SearchSettings

AgentName = Literal["knowledge", "coding", "research"]
TaskStatus = Literal["pending", "done", "failed", "skipped"]


class RunOptions(Frozen):
    """How one question is answered. "agents" plans and delegates, "search" runs a fixed document search."""

    mode: Literal["agents", "search"] = "search"
    search: SearchSettings | None = None  # None means documents are not used in "search" mode
    context: ContextSettings = ContextSettings()
    memory: bool = True


class TaskBrief(Frozen):
    """All that an agent is told. It never sees the chat or the other agents."""

    id: str
    agent: AgentName
    objective: str
    depends_on: tuple[str, ...] = ()


class Finding(Frozen):
    id: str  # the task's id
    agent: str
    objective: str
    status: Literal["complete", "partial", "failed"]
    text: str
    source_ids: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()


class Approval(Frozen):
    """An action that waits for the user."""

    id: str
    agent: str
    action: str
    arguments: dict[str, Any]
    reason: str


class Decision(Frozen):
    choice: Literal["approve", "edit", "reject"]
    arguments: dict[str, Any] = {}
