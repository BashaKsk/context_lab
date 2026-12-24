"""The live map: you, the harness, the context window, the model and the reply, with what the harness uses below.

A box lights up only when a recorded event says that part ran. To add a box, add it to its group.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.events.models import (
    AgentEvent,
    ApprovalEvent,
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
from src.schemas.context import ContextCategory
from src.schemas.engineering import ContextSettings
from src.ui.visualizations.context_window import CATEGORY_STYLE, short

AGENTS_PAGE = "pages/agent_graph.py"
RETRIEVAL_PAGE = "pages/knowledge_base.py"
CONTEXT_PAGE = "pages/context_inspector.py"
MEMORY_PAGE = "pages/memory_inspector.py"

State = Literal["ready", "started", "completed", "failed", "cancelled", "skipped"]


@dataclass(frozen=True)
class Box:
    id: str
    label: str
    help: str
    page: str = AGENTS_PAGE


@dataclass(frozen=True)
class PlacedBox:
    box: Box
    x: float
    y: float  # top
    width: float
    height: float
    color: str = ""  # only the blocks of the context window have their own


@dataclass(frozen=True)
class Group:
    title: str
    x: float
    y: float
    width: float
    height: float
    rows: tuple[Box, ...] = ()  # stacked from top to bottom


@dataclass(frozen=True)
class BoxState:
    state: State
    note: str = ""
    detail: str = ""  # shown on hover
    items: str = ""  # what is inside, for the blocks of the context window


USER = Box("user", "User", "You.")
QUESTION = Box("question", "User prompt", "Your message starts a run.")
PLANNER = Box("planner", "Planner", "Plans the work and hands tasks to the workers.")
DOCUMENTS = Box("documents", "Documents", "This worker searches your documents.")
CODE = Box("code", "Code", "This worker searches and explains source code.")
WEB = Box("web", "Web", "This worker searches the web and compares sources.")
EMAIL = Box("email", "Email", "This worker reads your Gmail. It cannot send, change or delete any.")
VERIFIER = Box("verifier", "Verifier", "Checks the findings against their sources.")
LOOP = Box("loop", "Try again", "Sends weak findings back to the workers, up to 5 times.")
MODEL = Box("model", "Model", "Reads the context window and replies, or asks for a tool.", CONTEXT_PAGE)
ANSWER = Box("answer", "Response", "The finished reply.")

TOOLS = (
    Box("search_documents", "Search documents", "Searches your files.", RETRIEVAL_PAGE),
    Box("search_code", "Search code", "Finds and reads source code."),
    Box("web_search", "Search web", "Searches the web, after your yes."),
    Box("search_email", "Search Gmail", "Finds emails, once Gmail is connected."),
    Box("read_email", "Read email", "Opens one whole email."),
    Box("load_github", "Load from GitHub", "Downloads a public repository, after your yes."),
    Box("read_scratchpad", "Read scratchpad", "Opens a result that was moved out.", MEMORY_PAGE),
    Box("find_tools", "Find tools", "Chooses which few tools an agent gets, and finds more."),
)
HOOKS = (
    Box("load_memory", "Load memory", "Adds saved memories that fit the question.", MEMORY_PAGE),
    Box("deduplicate", "Deduplicate", "Sends repeated content only once.", CONTEXT_PAGE),
    Box("extract", "Extract", "Keeps only the useful passages of a long source.", CONTEXT_PAGE),
    Box("offload", "Scratchpad", "Moves a large result out and leaves a reference.", CONTEXT_PAGE),
    Box("compact", "Compact", "Turns older messages into one short record.", CONTEXT_PAGE),
    Box("truncate", "Truncate", "Cuts text to fit, as a last resort.", CONTEXT_PAGE),
    Box("ask_you", "Ask you", "Waits for your yes before some actions."),
    Box("save_memory", "Save memory", "Keeps lasting facts and rules for later chats.", MEMORY_PAGE),
)
DATA_SOURCES = (
    Box("source_documents", "Your files", "The files you added.", RETRIEVAL_PAGE),
    Box("source_code", "Source code", "The source files you added or loaded.", RETRIEVAL_PAGE),
    Box("source_web", "Web, GitHub", "Outside sources, used only after your yes."),
    Box("source_gmail", "Gmail", "Your inbox. ContextLab only searches and reads it."),
    Box("scratchpad", "Scratchpad", "Holds what was moved out of a window.", MEMORY_PAGE),
)
MEMORY = (
    Box("short_term", "Messages", "This chat, saved by LangGraph after every step.", MEMORY_PAGE),
    Box("semantic", "Facts", "What you told it about you and your work.", MEMORY_PAGE),
    Box("procedural", "Rules", "How you want answers. Saved only after your yes.", MEMORY_PAGE),
    Box("episodic", "Past tasks", "What was answered earlier, and by which agents.", MEMORY_PAGE),
)
WINDOW = {
    ContextCategory.SYSTEM: "System prompt",
    ContextCategory.USER: "User prompt",
    ContextCategory.HISTORY: "Messages",
    ContextCategory.TOOL_DEFINITIONS: "Tool definitions",
    ContextCategory.TOOL_OUTPUTS: "Tool outputs",
    ContextCategory.RETRIEVED: "Documents",
    ContextCategory.MEMORIES: "Memories",
}
FREE = Box(
    "window_free", "Free space", "Room left before older and longer items are shortened.", CONTEXT_PAGE
)

# Which boxes an event lights up.
PATTERN_BOXES: dict[PatternName, tuple[str, ...]] = {
    PatternName.DEDUPLICATION: ("deduplicate",),
    PatternName.EXTRACTION: ("extract",),
    PatternName.OFFLOADING: ("offload",),
    PatternName.COMPACTION: ("compact",),
    PatternName.TRUNCATION: ("truncate",),
    PatternName.RESTORATION: ("read_scratchpad",),
    PatternName.TOOL_SELECTION: ("find_tools",),
    # These have an event of their own that lights the box.
    PatternName.ISOLATION: (),
    PatternName.MEMORY_RETRIEVAL: (),
    PatternName.MEMORY_WRITE: (),
}
STEP_BOX = {
    "prepare": "planner",
    "load_memory": "load_memory",
    "save_memory": "save_memory",
    "documents": "documents",
    "code": "code",
    "web": "web",
    "email": "email",
}
TOOL_BOXES = {
    "search_documents": ("search_documents", "source_documents"),
    "get_surrounding_text": ("search_documents", "source_documents"),
    "list_documents": ("search_documents", "source_documents"),
    "list_files": ("search_code", "source_code"),
    "grep_code": ("search_code", "source_code"),
    "search_code": ("search_code", "source_code"),
    "read_lines": ("search_code", "source_code"),
    "load_github_repo": ("load_github", "source_web"),
    "web_search": ("web_search", "source_web"),
    "search_email": ("search_email", "source_gmail"),
    "read_email": ("read_email", "source_gmail"),
    "read_scratchpad": ("read_scratchpad", "scratchpad"),
    "list_scratchpad": ("read_scratchpad", "scratchpad"),
    "find_tools": ("find_tools",),
}

# Layout, in chart units. y grows downward.
WIDTH, HEIGHT = 1000, 400
_TITLE = 20  # room for a group's title
_USAGE = 24  # room for the bar that shows how full the window is
GROUPS = (
    Group("Harness", 205, 0, 385, 158),
    Group("Workers", 341, 20, 124, 134),
    Group("Tools", 0, 172, 162, 228, TOOLS),
    Group("Hooks", 170, 172, 150, 228, HOOKS),
    Group("Data sources", 328, 172, 135, 228, DATA_SOURCES),
    Group("Memory", 471, 172, 119, 228, MEMORY),
    Group("Context window", 625, 0, 200, HEIGHT),
)


def _stack(group: Group) -> list[PlacedBox]:
    """The rows of a group. A short list keeps the same row height as the longest one."""
    step = (group.height - _TITLE - 4) / len(HOOKS)
    return [
        PlacedBox(box, group.x + 5, group.y + _TITLE + index * step, group.width - 10, step - 3)
        for index, box in enumerate(group.rows)
    ]


def _window(group: Group) -> list[PlacedBox]:
    top = group.y + _TITLE + _USAGE
    step = (group.height - _TITLE - _USAGE - 3) / (len(WINDOW) + 1)
    blocks = [
        (
            Box(f"window_{category}", label, "Part of the newest model call.", CONTEXT_PAGE),
            CATEGORY_STYLE[category][1],
        )
        for category, label in WINDOW.items()
    ]
    return [
        PlacedBox(box, group.x + 8, top + index * step, group.width - 16, step - 3, color)
        for index, (box, color) in enumerate([*blocks, (FREE, "#cbd5e1")])
    ]


BOXES = [
    PlacedBox(USER, 0, 63, 66, 44),
    PlacedBox(QUESTION, 84, 63, 103, 44),
    PlacedBox(PLANNER, 213, 63, 112, 44),
    PlacedBox(DOCUMENTS, 347, 41, 112, 25),
    PlacedBox(CODE, 347, 68.5, 112, 25),
    PlacedBox(WEB, 347, 96, 112, 25),
    PlacedBox(EMAIL, 347, 123.5, 112, 25),
    PlacedBox(VERIFIER, 481, 63, 101, 44),
    PlacedBox(LOOP, 481, 124, 101, 24),
    *(placed for group in GROUPS for placed in _stack(group)),
    *_window(GROUPS[-1]),
    PlacedBox(MODEL, 860, 55, 140, 60),
    PlacedBox(ANSWER, 860, 205, 140, 60),
]
_BY_ID = {placed.box.id: placed for placed in BOXES}


def boxes_for(event: Event) -> tuple[str, ...]:
    match event:
        case RunEvent():
            return ("user", "question") if event.status == "started" else ("answer",)
        case AgentEvent():
            return (STEP_BOX[event.step],)
        case ModelCallEvent():
            return ("model", "answer") if event.role == "main" else ("model",)
        case RetrievalEvent():
            # A stage that is skipped does not mean that the search was.
            return () if event.status == "skipped" else ("search_documents", "source_documents")
        case CheckpointEvent():
            return ("short_term",)
        case ContextOperationEvent():
            boxes = PATTERN_BOXES[event.pattern]
            return (*boxes, "scratchpad") if event.scratchpad_refs else boxes
        case ToolCallEvent():
            boxes = TOOL_BOXES.get(event.tool_name, ())  # a model can make up a name
            return boxes[:1] if event.status == "skipped" else boxes
        case PlanEvent():
            return ("planner",)
        case CritiqueEvent():
            return ("verifier",)
        case RoutingEvent():
            return ("loop",) if (event.source, event.reason) == ("verifier", "insufficient") else ()
        case MemoryEvent():
            return (event.memory_kind,)
        case ApprovalEvent():
            return ("ask_you",)
    raise ValueError(f"{event.kind} has no place on the map")


def _duration(ms: float) -> str:
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def _note(box_id: str, event: Event, times: int) -> str:
    if event.status == "started":
        return "●"
    if isinstance(event, ContextOperationEvent) and event.status == "completed":
        saved = event.tokens_before.value - event.tokens_after.value
        return f"−{short(saved)} tokens" if saved > 0 else "✓"
    if box_id in ("short_term", "loop"):
        return f"✓ {times}×"
    mark = {"completed": "✓", "failed": "✕", "cancelled": "■", "skipped": "–"}[event.status]
    timed = event.duration_ms is not None and event.status == "completed"
    return f"{mark} {_duration(event.duration_ms)}" if timed else mark


def map_states(events: Sequence[Event], limit: int = ContextSettings().working_limit) -> dict[str, BoxState]:
    """The state of every box, worked out only from recorded events."""
    states = {placed.box.id: BoxState("ready") for placed in BOXES}
    times: dict[str, int] = {}
    for event in events:
        for box_id in boxes_for(event):
            if event.status == "skipped" and states[box_id].state == "completed":
                continue  # it did run earlier for this question
            if event.status != "started":
                times[box_id] = times.get(box_id, 0) + 1
            detail = getattr(event, "explanation", "")
            if box_id in ("user", "question"):  # received, so already done
                states[box_id] = BoxState("completed")
            else:
                states[box_id] = BoxState(event.status, _note(box_id, event, times.get(box_id, 0)), detail)
    states.update(_window_states(_window_call(events), limit))
    return states


def _window_call(events: Sequence[Event]) -> ModelCallEvent | None:
    """The newest call of an agent or of the answer. Small helper calls are left out."""
    calls = (item for item in reversed(events) if isinstance(item, ModelCallEvent) and item.role != "utility")
    return next(calls, None)


def _window_states(call: ModelCallEvent | None, limit: int) -> dict[str, BoxState]:
    """What that call received, block by block, and the room that was left."""
    used = call.input_tokens.value if call else 0
    result = {FREE.id: BoxState("ready", _amount(max(0, limit - used), limit))}
    for item in call.input_split if call else ():
        if item.tokens.value:
            labels = [block.label for block in call.context.blocks if block.category == item.category]
            state = "started" if call.status == "started" else "completed"
            result[f"window_{item.category}"] = BoxState(
                state, _amount(item.tokens.value, limit), "\n".join(labels), ", ".join(labels)
            )
    return result


def _amount(tokens: int, limit: int) -> str:
    return f"{short(tokens)} · {tokens / limit:.0%}" if tokens >= limit / 100 else f"{short(tokens)} · <1%"


def _usage(call: ModelCallEvent | None, limit: int) -> dict:
    """The bar above the blocks. Over the limit it shows shares of what was sent, so it never overflows."""
    group, used = GROUPS[-1], call.input_tokens.value if call else 0
    about = "" if call is None or call.usage else "~"
    return {
        "x": group.x + 8,
        "y": group.y + _TITLE,
        "width": group.width - 16,
        "height": _USAGE - 3,
        "text": f"{used / limit:.0%} used · {about}{short(used)} / {short(limit)}",
        "parts": [
            {"color": CATEGORY_STYLE[item.category][1], "share": item.tokens.value / max(used, limit)}
            for item in (call.input_split if call else ())
        ],
    }


def _lines() -> list[dict]:
    def across(start: float, end: float, y: float) -> dict:
        return {"x1": start, "y1": y, "x2": end, "y2": y, "to": "right" if end > start else "left"}

    def right(box_id: str) -> float:
        return _BY_ID[box_id].x + _BY_ID[box_id].width

    middle = 85
    harness, workers, window = GROUPS[0], GROUPS[1], GROUPS[-1]
    lines = [
        across(right("user"), _BY_ID["question"].x, middle),
        across(right("question"), harness.x, middle),
        across(right("planner"), workers.x, middle),
        across(workers.x + workers.width, _BY_ID["verifier"].x, middle),
        across(harness.x + harness.width, window.x, middle),
        across(window.x + window.width, _BY_ID["model"].x, middle),
    ]
    loop = _BY_ID["loop"]
    lines.append(across(loop.x, workers.x + workers.width, loop.y + loop.height / 2))
    for start, end in (("model", "answer"), ("verifier", "loop")):
        top, bottom = _BY_ID[start], _BY_ID[end]
        x = top.x + top.width / 2
        lines.append({"x1": x, "y1": top.y + top.height, "x2": x, "y2": bottom.y, "to": "down"})
    return lines


def page_for(box_id: str) -> str | None:
    placed = _BY_ID.get(box_id)
    return placed.box.page if placed else None


def map_data(events: Sequence[Event], limit: int = ContextSettings().working_limit) -> dict:
    """Everything the browser needs to draw the map."""
    states = map_states(events, limit)
    return {
        "usage": _usage(_window_call(events), limit),
        "width": WIDTH,
        "height": HEIGHT,
        "groups": [
            {"title": group.title, "x": group.x, "y": group.y, "width": group.width, "height": group.height}
            for group in GROUPS
        ],
        "lines": _lines(),
        "boxes": [
            {
                "id": placed.box.id,
                "label": placed.box.label,
                "help": placed.box.help,
                "x": placed.x,
                "y": placed.y,
                "width": placed.width,
                "height": placed.height,
                "color": placed.color,
                "state": states[placed.box.id].state,
                "note": states[placed.box.id].note,
                "detail": states[placed.box.id].detail,
                "items": states[placed.box.id].items,
            }
            for placed in BOXES
        ],
    }
