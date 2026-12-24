"""The list of agent steps under an answer, worked out only from recorded events."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from html import escape

from src.events.models import (
    AgentEvent,
    ApprovalEvent,
    ContextOperationEvent,
    CritiqueEvent,
    Event,
    MemoryEvent,
    ModelCallEvent,
    PatternName,
    PlanEvent,
    RetrievalEvent,
    ToolCallEvent,
)
from src.ui.components.timeline import STAGE_NAME
from src.ui.visualizations.patterns import TITLES

WORKERS = ("documents", "code", "web")
CALL_FOR = {
    "plan": "planning",
    "critique": "checking the findings",
    "answer": "writing the answer",
    "extract_memories": "looking for things to remember",
    "compact": "compacting older messages",
    "grade": "grading the passages",
}
TOOL_DOES = {
    "search_documents": "Searching your files",
    "get_surrounding_text": "Reading around a passage",
    "list_documents": "Listing your files",
    "list_files": "Listing the source files",
    "grep_code": "Finding exact text in the code",
    "search_code": "Searching the code",
    "read_lines": "Reading code",
    "load_github_repo": "Loading from GitHub",
    "web_search": "Searching the web",
    "read_scratchpad": "Reading the scratchpad",
    "list_scratchpad": "Listing the scratchpad",
    "find_tools": "Searching for tools",
}
# These have a line of their own from another event, or say nothing about the work.
_QUIET = (PatternName.ISOLATION, PatternName.MEMORY_RETRIEVAL, PatternName.MEMORY_WRITE)

_STYLE = """<style>
.steps{font-size:13px;line-height:1.4;color:#1f2937;border:1px solid #e2e5ee;border-radius:12px;background:#fff}
.steps summary{display:flex;gap:8px;align-items:center;padding:8px 12px;cursor:pointer;list-style:none}
.steps summary::-webkit-details-marker{display:none}
.steps summary::after{content:"›";margin-left:auto;color:#64748b;font-size:16px;line-height:1}
.steps details[open] summary::after{transform:rotate(90deg)}
.steps .soft{color:#6b7280}
.steps .list{border-top:1px solid #e2e5ee;padding:8px 12px;max-height:340px;overflow:auto}
.steps .step{display:flex;gap:8px;align-items:baseline;padding:4px 0 0}
.steps .step>span:nth-child(2){flex:1;min-width:0;overflow-wrap:anywhere}
.steps .tag{flex:none;background:#eef3ff;color:#2f5fd0;border-radius:3px;padding:1px 6px;font-size:12px}
.steps .bad{background:#fee2e2;color:#991b1b}
.steps .time{flex:none;color:#6b7280;font-variant-numeric:tabular-nums}
.steps .more{color:#6b7280;padding:1px 0 4px;overflow-wrap:anywhere}
.working{display:flex;gap:9px;align-items:center;font-size:14px;color:#374151;padding:2px 0}
.spin{flex:none;box-sizing:border-box;display:inline-block;width:15px;height:15px;border-radius:50%;
border:2px solid #cbd8f5;border-top-color:#2f5fd0;animation:agent-spin 1s linear infinite}
.steps .spin{width:11px;height:11px}
@keyframes agent-spin{to{transform:rotate(360deg)}}
</style>"""


@dataclass(frozen=True)
class Step:
    tag: str
    title: str
    detail: str
    at: datetime  # when it ended, or started if it still runs
    running: bool = False
    failed: bool = False


def steps(events: Sequence[Event]) -> list[Step]:
    """In the order they ended. What still runs comes last."""
    latest: dict[str, Event] = {}
    for event in events:
        latest[event.span_id] = event
    # Inside an agent, the tool call already stands for its search stages.
    has_tools = any(isinstance(event, ToolCallEvent) for event in latest.values())
    found, calls = [], 0
    for event in latest.values():
        if isinstance(event, ModelCallEvent):
            calls += 1
        if isinstance(event, RetrievalEvent) and has_tools:
            continue
        if text := _describe(event, calls):
            tag, title, detail = text
            running = event.status == "started" and not _is_worker(event)
            found.append(Step(tag, title, detail, event.timestamp, running, event.status == "failed"))
    return sorted(found, key=lambda step: (step.running, step.at))


def _is_worker(event: Event) -> bool:
    return isinstance(event, AgentEvent) and event.step in WORKERS


def _describe(event: Event, number: int) -> tuple[str, str, str] | None:
    """The tag, the title and the grey line below it. None when the event is not worth a line."""
    if event.status == "skipped" and not isinstance(event, ToolCallEvent | ApprovalEvent):
        return None
    match event:
        case PlanEvent():
            count = len(event.tasks)
            title = f"Planned {count} {'task' if count == 1 else 'tasks'}" if count else "No worker is needed"
            if event.status == "started":
                title = "Planning"
            return "plan", title, "; ".join(f"{task.agent}: {task.objective}" for task in event.tasks)
        case AgentEvent() if _is_worker(event):
            state = {"started": "started", "completed": "finished"}.get(event.status, event.status)
            return "worker", f"{event.step.capitalize()} worker {state}", event.explanation
        case ModelCallEvent():
            does = CALL_FOR.get(event.step, f"{event.step.replace('_', ' ')} worker")
            again = f", attempt {event.attempt}" if event.attempt > 1 else ""
            return "model", f"Model call {number}: {does}{again}", _tokens(event)
        case ToolCallEvent():
            title = f"{TOOL_DOES.get(event.tool_name, event.tool_name)}{_arguments(event.arguments)}"
            size = f"Result: {event.output_tokens} tokens" if event.output_tokens else ""
            return "tools", title, event.error or size
        case RetrievalEvent():
            kept = f"{event.candidates_in:,} → {event.candidates_out:,}" if event.candidates_out else ""
            return "search", f"Search: {STAGE_NAME[event.stage]}", kept
        case ContextOperationEvent(pattern=PatternName.TOOL_SELECTION):
            names = ", ".join(block.label for block in event.output_context.blocks)
            return "tools", f"Loaded {names}", ""
        case ContextOperationEvent() if event.pattern not in _QUIET:
            return "context", TITLES[event.pattern], event.explanation
        case MemoryEvent():
            return (
                "memory",
                "Read a memory" if event.action == "read" else "Saved a memory",
                event.explanation,
            )
        case CritiqueEvent():
            title = {"sufficient": "Findings are good", "insufficient": "Findings are weak"}[event.verdict]
            return "verifier", "Checking" if event.status == "started" else title, event.explanation
        case ApprovalEvent():
            waiting = event.status == "started"
            return "you", "Waiting for your yes" if waiting else event.explanation, event.action
    return None


def _tokens(event: ModelCallEvent) -> str:
    if event.error:
        return event.error
    parts = [f"{event.input_tokens} tokens in"]
    if event.usage and event.usage.cached_input_tokens:
        parts.append(f"{event.usage.cached_input_tokens:,} read from cache")
    if event.output_tokens:
        parts.append(f"{event.output_tokens} out")
    return " · ".join(parts)


def _arguments(text: str) -> str:
    try:
        values = [str(value) for value in json.loads(text).values() if value not in ("", None)]
    except (ValueError, AttributeError):
        return ""
    return f": {', '.join(values)[:120]}" if values else ""


def working_html(events: Sequence[Event], seconds: float) -> str:
    """The line with the turning icon: what is happening now, and for how long."""
    now = next((step.title for step in reversed(steps(events)) if step.running), "Working on it")
    return f'{_STYLE}<div class="working">{_spin(seconds)}<span>{escape(now)}…</span><span>{seconds:.0f}s</span></div>'


def _spin(seconds: float) -> str:
    # The panel is redrawn while it runs. Starting part-way through keeps the turn smooth.
    return f'<i class="spin" style="animation-delay:-{seconds % 1:.2f}s"></i>'


def steps_html(events: Sequence[Event], started_at: datetime, seconds: float, *, is_open: bool) -> str:
    """Times count from the question, so the last one is how long the whole answer took."""
    found = steps(events)
    if not found:
        return ""
    active = events[-1].kind != "run"
    rows = []
    for step in found:
        after = max(0.0, (step.at - started_at).total_seconds())
        time = _spin(seconds) if step.running and active else f"{after:.1f}s"
        rows.append(
            f'<div class="step"><span class="tag{" bad" if step.failed else ""}">{escape(step.tag)}</span>'
            f'<span>{escape(step.title)}</span><span class="time">{time}</span></div>'
        )
        if step.detail:
            rows.append(f'<div class="more">{escape(step.detail)}</div>')
    count = f"{len(found)} {'step' if len(found) == 1 else 'steps'}"
    return (
        f'{_STYLE}<div class="steps"><details{" open" if is_open else ""}><summary><b>Agent steps</b>'
        f'<span class="soft">{count} · {seconds:.1f}s</span></summary>'
        f'<div class="list">{"".join(rows)}</div></details></div>'
    )
