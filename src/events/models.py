"""The event contract between the engine and the screen. See docs/EVENT_SCHEMA.md."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field, TypeAdapter

from src.schemas.context import CategoryTokens, ContextView, Frozen, TokenCount
from src.schemas.rag import RetrievalStage

EventStatus = Literal["started", "completed", "failed", "skipped", "cancelled"]


class PatternName(StrEnum):
    DEDUPLICATION = "deduplication"
    PRUNING = "pruning"
    EXTRACTION = "extraction"
    TRUNCATION = "truncation"
    COMPACTION = "compaction"
    SUMMARIZATION = "summarization"
    OFFLOADING = "scratchpad_offloading"
    RESTORATION = "context_restoration"
    ISOLATION = "context_isolation"
    TOOL_SELECTION = "dynamic_tool_selection"
    RELEVANCE_FILTER = "relevance_filter"
    MEMORY_RETRIEVAL = "memory_retrieval"
    MEMORY_WRITE = "memory_write"
    BUDGETING = "token_budgeting"
    QUARANTINE = "quarantine"
    FAILURE_CHECK = "failure_check"


class Usage(Frozen):
    """Token usage exactly as the provider reported it."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = None
    reasoning_tokens: int | None = None  # part of output_tokens, billed but not shown


class TextSpan(Frozen):
    start: int = Field(ge=0)
    end: int = Field(ge=0)


class ItemChange(Frozen):
    block_id: str
    reason: str
    score: float | None = None
    detail: str | None = None


class Transformation(Frozen):
    source_ids: tuple[str, ...]
    result_id: str
    spans: tuple[TextSpan, ...] = ()


class EventBase(Frozen):
    schema_version: Literal[1] = 1
    event_id: str = Field(default_factory=lambda: uuid4().hex)
    seq: int | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    run_id: str
    session_id: str
    agent_name: str
    step: str
    task_id: str | None = None
    namespace: tuple[str, ...] = ()
    span_id: str
    parent_span_id: str | None = None
    status: EventStatus
    duration_ms: float | None = None
    attempt: int = Field(default=1, ge=1)
    dedupe_key: str
    replayed: bool = False


class RunEvent(EventBase):
    kind: Literal["run"] = "run"
    question: str
    model: str
    is_demo_model: bool
    detail: str | None = None


class AgentEvent(EventBase):
    kind: Literal["agent"] = "agent"
    explanation: str


class ModelCallEvent(EventBase):
    kind: Literal["model_call"] = "model_call"
    model: str
    role: str
    is_demo_model: bool
    context: ContextView
    input_tokens: TokenCount
    output_tokens: TokenCount | None = None
    input_split: tuple[CategoryTokens, ...] = ()
    usage: Usage | None = None
    time_to_first_token_ms: float | None = None
    stop_reason: str | None = None
    error: str | None = None


class StageHit(Frozen):
    chunk_id: str
    label: str
    rank: int
    score: float


class RetrievalEvent(EventBase):
    """One stage of a document search."""

    kind: Literal["retrieval"] = "retrieval"
    stage: RetrievalStage
    queries: tuple[str, ...] = ()
    candidates_in: int = 0
    candidates_out: int = 0
    hits: tuple[StageHit, ...] = ()  # the best ones, not always all
    explanation: str
    error: str | None = None


class CheckpointEvent(EventBase):
    """LangGraph saved the conversation state (short-term memory)."""

    kind: Literal["checkpoint"] = "checkpoint"
    message_count: int = Field(ge=0)


class ToolCallEvent(EventBase):
    kind: Literal["tool_call"] = "tool_call"
    tool_name: str
    arguments: str
    output_tokens: TokenCount | None = None
    error: str | None = None


class BudgetEvent(EventBase):
    kind: Literal["budget"] = "budget"
    limit: int
    used: TokenCount
    action: str


class ContextOperationEvent(EventBase):
    kind: Literal["context_operation"] = "context_operation"
    pattern: PatternName
    fidelity: Literal["lossless", "lossy"]
    recoverable: bool
    input_context: ContextView
    output_context: ContextView
    tokens_before: TokenCount
    tokens_after: TokenCount
    removed: tuple[ItemChange, ...] = ()
    retained: tuple[str, ...] = ()
    offloaded: tuple[ItemChange, ...] = ()
    transformed: tuple[Transformation, ...] = ()
    scratchpad_refs: tuple[str, ...] = ()
    model_usage: Usage | None = None
    explanation: str


class PlannedTask(Frozen):
    id: str
    agent: str
    objective: str
    depends_on: tuple[str, ...] = ()


class PlanEvent(EventBase):
    kind: Literal["plan"] = "plan"
    tasks: tuple[PlannedTask, ...]
    explanation: str


class RoutingEvent(EventBase):
    """Which way the graph went, and the rule that decided it."""

    kind: Literal["routing"] = "routing"
    source: str
    target: str
    reason: str
    explanation: str


class MemoryEvent(EventBase):
    kind: Literal["memory"] = "memory"
    action: Literal["read", "added", "updated", "replaced", "rejected", "deleted"]
    memory_kind: Literal["semantic", "episodic", "procedural"]
    record_ids: tuple[str, ...] = ()
    explanation: str


class CritiqueEvent(EventBase):
    kind: Literal["critique"] = "critique"
    verdict: Literal["sufficient", "insufficient"]
    problems: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    follow_ups: tuple[PlannedTask, ...] = ()
    explanation: str


class ApprovalEvent(EventBase):
    kind: Literal["approval"] = "approval"
    action: str
    arguments: str
    decision: Literal["waiting", "approve", "edit", "reject"]
    explanation: str


Event = Annotated[
    RunEvent
    | AgentEvent
    | ModelCallEvent
    | RetrievalEvent
    | CheckpointEvent
    | ToolCallEvent
    | BudgetEvent
    | ContextOperationEvent
    | PlanEvent
    | RoutingEvent
    | MemoryEvent
    | CritiqueEvent
    | ApprovalEvent,
    Field(discriminator="kind"),
]
event_adapter: TypeAdapter[Event] = TypeAdapter(Event)
