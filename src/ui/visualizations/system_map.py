"""The high-level design, drawn as a live map.

A box lights up only when an event says that part ran. Parts that are not built
yet are greyed out and show the phase they arrive in.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.events.models import (
    AgentEvent,
    ApprovalEvent,
    BudgetEvent,
    CheckpointEvent,
    ContextOperationEvent,
    CritiqueEvent,
    Event,
    MemoryEvent,
    ModelCallEvent,
    PatternName,
    PlanEvent,
    RetrievalEvent,
    RoutingEvent,
    RunEvent,
    ToolCallEvent,
)
from src.schemas.rag import RetrievalStage

BUILT_PHASE = 7

AGENTS_PAGE = "pages/agent_graph.py"
RETRIEVAL_PAGE = "pages/knowledge_base.py"
CONTEXT_PAGE = "pages/context_inspector.py"
MEMORY_PAGE = "pages/memory_inspector.py"

State = Literal["later", "ready", "started", "completed", "failed", "cancelled", "skipped"]


@dataclass(frozen=True)
class Box:
    id: str
    label: str
    phase: int
    help: str


@dataclass(frozen=True)
class PlacedBox:
    box: Box
    page: str
    x: float
    y: float  # centre
    width: float
    height: float


@dataclass(frozen=True)
class BoxState:
    state: State
    note: str = ""
    detail: str = ""  # shown on hover


QUESTION = Box("question", "Question", 1, "Your message starts a run.")
LOAD_MEMORY = Box("load_memory", "Load memory", 5, "Finds saved facts that fit the question.")
SUPERVISOR = Box("supervisor", "Supervisor", 6, "Plans the work and hands tasks to agents.")
DIRECT = Box("direct_answer", "Direct answer", 1, "Answers simple questions without other agents.")
KNOWLEDGE = Box(
    "knowledge", "Knowledge", 4, "Searches your documents, checks what it found, tries again if weak."
)
CODING = Box("coding", "Coding", 6, "Searches and explains source code.")
RESEARCH = Box("research", "Research", 6, "Searches the web and compares sources.")
CRITIC = Box("critic", "Critic", 6, "Checks claims against evidence and can send work back.")
ANSWER = Box("answer", "Answer", 1, "The finished reply.")
SAVE_MEMORY = Box("save_memory", "Save memory", 5, "Stores useful facts for later.")

RETRIEVAL = [
    Box("rewrite", "Rewrite", 2, "Rewords the question so it searches better."),
    Box("multi_query", "Multi-query", 2, "Searches with several versions of the question."),
    Box("hyde", "HyDE", 2, "Writes a pretend answer and searches for text like it."),
    Box("decompose", "Decompose", 2, "Splits a big question into smaller ones."),
    Box("dense", "Vectors", 2, "Finds text with a similar meaning."),
    Box("bm25", "BM25", 2, "Finds text with the same words."),
    Box("rrf", "RRF", 2, "Merges the two result lists by rank."),
    Box("rerank", "Rerank", 2, "A second model re-orders the best results."),
    Box("grade", "Grade", 2, "Marks each result as relevant or not."),
    Box("top_k", "Top-K", 2, "Decides how many results are worth keeping."),
    Box("compress", "Compress", 2, "Keeps only the useful sentences."),
]
CONTEXT_TOP = [
    Box("tool_selection", "Select tools", 4, "Offers the model only the tools this task needs."),
    Box("isolation", "Isolate", 3, "Gives each agent its own separate context."),
    Box("assemble", "Assemble", 1, "Collects everything the next model call might need."),
    Box("quarantine", "Quarantine", 3, "Holds back text that tries to give the model orders."),
    Box("deduplicate", "Deduplicate", 3, "Merges repeated content into one copy."),
    Box("prune", "Prune", 3, "Removes irrelevant or out-of-date content."),
    Box("failure_check", "Risk checks", 3, "Looks for rot, poisoning, clash, confusion and distraction."),
    Box("extract", "Extract", 3, "Pulls the relevant passages out of long documents."),
]
CONTEXT_BOTTOM = [
    Box("offload", "Offload", 3, "Moves large tool results out and leaves a reference."),
    Box("restore", "Restore", 3, "Brings moved content back when it is needed."),
    Box("budget", "Token budget", 3, "Decides how much room each kind of content gets."),
    Box("compact", "Compact", 3, "Turns many old messages into one short record."),
    Box("summarize", "Summarise", 3, "Shortens one long item."),
    Box("truncate", "Truncate", 3, "Cuts text to fit, as a last resort."),
    Box("final_context", "Final context", 1, "Exactly what is sent to the model."),
    Box("model", "Model call", 1, "The language model reads the context and replies."),
]
STORES = [
    Box("short_term", "Short-term", 1, "This chat, saved by LangGraph after every step."),
    Box("semantic", "Semantic", 5, "Facts."),
    Box("episodic", "Episodic", 5, "What happened in earlier tasks."),
    Box("procedural", "Procedural", 5, "Instructions on how to behave."),
    Box("scratchpad", "Scratchpad", 3, "Where offloaded content waits."),
    Box("vector_index", "Vector index", 2, "Your documents as vectors, in FAISS."),
    Box("tool_registry", "Tool registry", 4, "Every tool the agents could use."),
    Box("external", "Web, GitHub", 6, "Outside sources, used only with your approval."),
]

PATTERN_BOX: dict[PatternName, str] = {
    PatternName.DEDUPLICATION: "deduplicate",
    PatternName.PRUNING: "prune",
    PatternName.EXTRACTION: "extract",
    PatternName.TRUNCATION: "truncate",
    PatternName.COMPACTION: "compact",
    PatternName.SUMMARIZATION: "summarize",
    PatternName.OFFLOADING: "offload",
    PatternName.RESTORATION: "restore",
    PatternName.ISOLATION: "isolation",
    PatternName.TOOL_SELECTION: "tool_selection",
    PatternName.RELEVANCE_FILTER: "prune",
    PatternName.MEMORY_RETRIEVAL: "load_memory",
    PatternName.MEMORY_WRITE: "save_memory",
    PatternName.BUDGETING: "budget",
    PatternName.QUARANTINE: "quarantine",
    PatternName.FAILURE_CHECK: "failure_check",
}
STEP_BOX = {
    "prepare": "assemble",
    "load_memory": "load_memory",
    "save_memory": "save_memory",
    "knowledge": "knowledge",
    "coding": "coding",
    "research": "research",
}
OUTSIDE_TOOLS = ("web_search", "load_github_repo")

# Layout, in chart units. y grows downward.
_LEFT, _RIGHT = 112, 1000
_LANES = {
    "Agents": (0, 158),
    "Retrieval (RAG)": (166, 222),
    "Context engineering": (230, 332),
    "Memory and stores": (340, 396),
}
HEIGHT = 396
_ROW = 40


def _row(boxes: Sequence[Box], page: str, centre: float, gap: float) -> list[PlacedBox]:
    width = (_RIGHT - _LEFT - 10 - gap * (len(boxes) - 1)) / len(boxes)
    return [
        PlacedBox(box, page, _LEFT + index * (width + gap), centre, width, _ROW)
        for index, box in enumerate(boxes)
    ]


def _place() -> list[PlacedBox]:
    width, middle = 112, 79
    columns = {
        QUESTION: 112, LOAD_MEMORY: 242, SUPERVISOR: 372, CRITIC: 646, ANSWER: 762, SAVE_MEMORY: 878,
    }  # fmt: skip
    agents = [
        PlacedBox(
            box, MEMORY_PAGE if "memory" in box.id else AGENTS_PAGE, x, middle, width - 14 * (x > 600), _ROW
        )
        for box, x in columns.items()
    ]
    agents += [
        PlacedBox(box, AGENTS_PAGE, 508, 21 + index * 38.5, 114, 32)
        for index, box in enumerate([DIRECT, KNOWLEDGE, CODING, RESEARCH])
    ]
    return [
        *agents,
        *_row(RETRIEVAL, RETRIEVAL_PAGE, 194, 8),
        *_row(CONTEXT_TOP, CONTEXT_PAGE, 256, 12),
        *_row(CONTEXT_BOTTOM, CONTEXT_PAGE, 306, 12),
        *_row(STORES, MEMORY_PAGE, 368, 12),
    ]


BOXES = _place()
_BY_ID = {placed.box.id: placed for placed in BOXES}


def boxes_for(event: Event) -> tuple[str, ...]:
    match event:
        case RunEvent():
            return ("question",) if event.status == "started" else ("answer",)
        case AgentEvent():
            return (STEP_BOX[event.step],)
        case ModelCallEvent(role="main"):
            return ("final_context", "model", "answer")
        case ModelCallEvent(role="worker") if event.step in STEP_BOX:
            return ("final_context", "model")
        case ModelCallEvent():
            return ("model",)
        case RetrievalEvent():
            uses_index = event.stage is RetrievalStage.DENSE and event.status != "skipped"
            return (event.stage.value, "vector_index") if uses_index else (event.stage.value,)
        case CheckpointEvent():
            return ("short_term",)
        case ContextOperationEvent():
            box_id = PATTERN_BOX[event.pattern]
            if event.pattern in (PatternName.MEMORY_RETRIEVAL, PatternName.MEMORY_WRITE):
                return ()  # the step itself already lights this box
            return (box_id, "scratchpad") if event.scratchpad_refs else (box_id,)
        case BudgetEvent():
            return ("budget",)
        case ToolCallEvent():
            outside = event.tool_name in OUTSIDE_TOOLS and event.status != "skipped"
            return ("tool_registry", "external") if outside else ("tool_registry",)
        case PlanEvent():
            return ("supervisor",)
        case RoutingEvent():
            direct = event.target == "answer" and event.source in ("load_memory", "plan")
            return ("direct_answer",) if direct else ()
        case CritiqueEvent():
            return ("critic",)
        case MemoryEvent():
            return (event.memory_kind,)
        case ApprovalEvent():
            return ()
    raise ValueError(f"{event.kind} has no place on the map")


def _duration(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def _note(box_id: str, event: Event, times: int) -> str:
    if box_id == "question":
        return "✓ received"
    if box_id == "final_context" and isinstance(event, ModelCallEvent):
        return f"{event.input_tokens} tokens"
    if event.status == "started":
        return "● running"
    if box_id == "short_term":
        return f"✓ saved {times}×"
    mark = {"completed": "✓", "failed": "✕ failed", "cancelled": "■ stopped", "skipped": "– skipped"}[
        event.status
    ]
    return f"{mark} {_duration(event.duration_ms)}" if event.duration_ms is not None else mark


def map_states(events: Sequence[Event]) -> dict[str, BoxState]:
    """The state of every box, worked out only from recorded events."""
    states = {
        placed.box.id: BoxState("later", f"Phase {placed.box.phase}")
        if placed.box.phase > BUILT_PHASE
        else BoxState("ready")
        for placed in BOXES
    }
    times: dict[str, int] = {}
    for event in events:
        for box_id in boxes_for(event):
            if event.status != "started":
                times[box_id] = times.get(box_id, 0) + 1
            # Receiving the question, or building the context for a call, is done once it starts.
            done = box_id in ("question", "final_context")
            states[box_id] = BoxState(
                "completed" if done else event.status,
                _note(box_id, event, times.get(box_id, 0)),
                getattr(event, "explanation", ""),
            )
    return states


def _lines() -> list[dict[str, float]]:
    def right(box_id: str) -> float:
        return _BY_ID[box_id].x + _BY_ID[box_id].width

    middle = _BY_ID["question"].y
    chain = [
        ("question", "load_memory"),
        ("load_memory", "supervisor"),
        ("critic", "answer"),
        ("answer", "save_memory"),
    ]
    lines = [{"x1": right(a), "y1": middle, "x2": _BY_ID[b].x, "y2": middle} for a, b in chain]
    for agent in ("direct_answer", "knowledge", "coding", "research"):
        placed = _BY_ID[agent]
        lines.append({"x1": right("supervisor"), "y1": middle, "x2": placed.x, "y2": placed.y})
        lines.append({"x1": right(agent), "y1": placed.y, "x2": _BY_ID["critic"].x, "y2": middle})
    return lines


def page_for(box_id: str) -> str | None:
    placed = _BY_ID.get(box_id)
    return placed.page if placed else None


def map_data(events: Sequence[Event]) -> dict:
    """Everything the browser needs to draw the map."""
    states = map_states(events)
    return {
        "width": _RIGHT,
        "height": HEIGHT,
        "lanes": [{"title": title, "top": top, "bottom": bottom} for title, (top, bottom) in _LANES.items()],
        "lines": _lines(),
        "boxes": [
            {
                "id": placed.box.id,
                "label": placed.box.label,
                "help": placed.box.help,
                "x": placed.x,
                "y": placed.y - placed.height / 2,
                "width": placed.width,
                "height": placed.height,
                "state": states[placed.box.id].state,
                "note": states[placed.box.id].note,
                "detail": states[placed.box.id].detail,
            }
            for placed in BOXES
        ],
    }
