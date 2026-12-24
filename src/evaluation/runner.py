"""Runs the test questions through the real app code, in a background thread, one question at a time."""

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from src.config.models import build_model, describe_error
from src.config.settings import Settings
from src.evaluation.dataset import TestQuestion, documents, long_history, questions
from src.evaluation.judge import mark
from src.evaluation.metrics import RetrievalScore, broken_rules, score_retrieval
from src.events.emitter import EventEmitter, RunCancelled
from src.events.model_calls import ModelCaller
from src.events.models import Event, ModelCallEvent, RunEvent, ToolCallEvent
from src.graphs.runner import Run
from src.graphs.session import SessionContext
from src.rag.models import LocalModels
from src.schemas.agents import RunOptions
from src.schemas.context import Frozen
from src.schemas.engineering import ContextSettings
from src.schemas.rag import ADVANCED, VANILLA

logger = logging.getLogger(__name__)

SMALL_WINDOW = 4_000  # tokens, so that the long scripted chat does not fit
HELPERS = ("compact", "summarize")
OFF = ContextSettings(enabled=False)


@dataclass(frozen=True)
class Arm:
    name: str
    options: RunOptions
    calls: tuple[int, int]  # the fewest and the most model calls for one question, the judge included


@dataclass(frozen=True)
class Comparison:
    title: str
    explanation: str
    arms: tuple[Arm, ...]
    long_chat: bool
    quick: tuple[str, ...]  # five questions that cover the different kinds

    def questions(self) -> list[TestQuestion]:
        """History questions need the long chat. A few document questions show what else a small window costs."""
        if self.long_chat:
            return [
                item for item in questions() if item.kind == "history" or item.id in ("q05", "q07", "q10")
            ]
        return [item for item in questions() if item.kind != "history"]


# Memory stays off, so that one question cannot help the next.
COMPARISONS = {
    "search": Comparison(
        "Vanilla, advanced and agents",
        "The same questions, answered with a plain search, a tuned search, and the supervisor with its agents.",
        (
            Arm("Vanilla", RunOptions(mode="search", search=VANILLA, memory=False), (2, 2)),
            Arm("Advanced", RunOptions(mode="search", search=ADVANCED, memory=False), (3, 3)),
            Arm("Agents", RunOptions(mode="agents", search=ADVANCED, memory=False), (3, 60)),
        ),
        long_chat=False,
        quick=("q07", "q14", "q18", "q20", "q21"),
    ),
    "context": Comparison(
        "Context engineering off and on",
        f"Questions at the end of a long chat. With it on, the window must fit in {SMALL_WINDOW:,} tokens.",
        (
            Arm("Off", RunOptions(mode="search", search=VANILLA, context=OFF, memory=False), (2, 2)),
            Arm(
                "On",
                RunOptions(
                    mode="search",
                    search=VANILLA,
                    context=ContextSettings(working_limit=SMALL_WINDOW),
                    memory=False,
                ),
                (2, 4),
            ),
        ),
        long_chat=True,
        quick=("q07", "q22", "q23", "q24", "q25"),
    ),
}


class Row(Frozen):
    """One question answered by one arm."""

    arm: str
    question_id: str
    kind: str
    question: str
    expected: str
    reply: str
    status: Literal["completed", "cancelled", "failed"]
    error: str | None = None
    retrieval: RetrievalScore | None = None
    correct: Literal["yes", "partly", "no"] | None = None  # None when it could not be marked
    supported: bool | None = None
    reason: str = ""
    problems: tuple[str, ...] = ()
    seconds: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    helper_tokens: int = 0  # part of the totals: what context engineering itself used
    model_calls: int = 0
    repeated_tool_calls: int = 0

    @property
    def key(self) -> str:
        return f"{self.arm}|{self.question_id}"


@dataclass
class Evaluation:
    comparison: str
    model_name: str
    judge_name: str
    planned: int
    has_vectors: bool
    status: Literal["running", "completed", "cancelled", "failed"] = "running"
    error: str | None = None
    current: str = ""
    rows: list[Row] = field(default_factory=list)  # finished rows stay when the test is stopped
    agreed: dict[str, bool] = field(default_factory=dict)  # row key: did a person agree with the judge?
    cancel: threading.Event = field(default_factory=threading.Event)


def expected_calls(comparison: Comparison, count: int) -> tuple[int, int]:
    return sum(arm.calls[0] for arm in comparison.arms) * count, sum(
        arm.calls[1] for arm in comparison.arms
    ) * count


def start(
    comparison_id: str,
    chosen: Sequence[TestQuestion],
    model_name: str,
    settings: Settings,
    models: LocalModels,
) -> Evaluation:
    comparison = COMPARISONS[comparison_id]
    # No web search and no repositories: nobody is there to approve them.
    settings = settings.model_copy(update={"tavily_api_key": None})
    build_model(settings.utility_model, settings)  # a missing key is reported now, not in the thread
    evaluation = Evaluation(
        comparison_id,
        model_name,
        settings.utility_model,
        planned=len(chosen) * len(comparison.arms),
        has_vectors=models.embedder() is not None,
    )
    threading.Thread(
        target=_work, args=(evaluation, comparison, list(chosen), settings, models), daemon=True
    ).start()
    return evaluation


def _work(
    evaluation: Evaluation,
    comparison: Comparison,
    chosen: list[TestQuestion],
    settings: Settings,
    models: LocalModels,
) -> None:
    try:
        # A session of its own: the user's chats, files and timeline are not touched.
        session = SessionContext.create(settings, models)
        session.knowledge.add(documents())
        for question in chosen:
            for arm in comparison.arms:
                if evaluation.cancel.is_set():
                    evaluation.status = "cancelled"
                    return
                evaluation.current = f"{arm.name}: {question.question}"
                row = _answer(evaluation, comparison, arm, question, session, settings)
                if row is None:
                    evaluation.status = "cancelled"
                    return
                evaluation.rows.append(row)
        evaluation.status = "completed"
    except Exception as error:
        logger.error("evaluation failed: %s", type(error).__name__)
        evaluation.error = describe_error(error)
        evaluation.status = "failed"
    finally:
        evaluation.current = ""


def _answer(
    evaluation: Evaluation,
    comparison: Comparison,
    arm: Arm,
    question: TestQuestion,
    session: SessionContext,
    settings: Settings,
) -> Row | None:
    """None when the user stopped the test before this question was finished."""
    session.new_conversation()
    if comparison.long_chat:
        session.runs.load_history(session.conversation_id, long_history(question))
    run = session.runs.start(
        question.question,
        conversation_id=session.conversation_id,
        model_name=evaluation.model_name,
        settings=settings,
        corpus=session.knowledge.corpus,
        options=arm.options,
    )
    while run.is_active:
        session.runs.wait(0.2)
        if evaluation.cancel.is_set():
            session.runs.cancel()
    if run.status == "cancelled":
        return None
    fields = _measure(session.events.events(run.run_id))
    fields |= {
        "arm": arm.name,
        "question_id": question.id,
        "kind": question.kind,
        "question": question.question,
        "expected": question.answer,
        "reply": run.text,
        "status": run.status,
        "error": run.error,
    }
    if run.status == "completed":
        fields["retrieval"] = score_retrieval(question.evidence, [source.text for source in run.sources])
        fields["problems"] = tuple(broken_rules(question, run.text))
        try:
            fields |= _mark(evaluation, question, run, session, settings)
        except RunCancelled:
            return None
        except Exception as error:
            fields["reason"] = f"Not marked. {describe_error(error)}"
    return Row(**fields)


def _mark(
    evaluation: Evaluation, question: TestQuestion, run: Run, session: SessionContext, settings: Settings
) -> dict:
    """The judge's own call is kept out of the row's tokens and time."""
    caller = ModelCaller(
        build_model(evaluation.judge_name, settings, thinking="none"),
        name=evaluation.judge_name,
        role="utility",
        is_demo=False,
        emitter=EventEmitter(
            lambda event: None, run_id=run.run_id, session_id=session.session_id, agent_name="judge"
        ),
        snapshots=session.snapshots,
        cancelled=evaluation.cancel,
    )
    result = mark(caller, question, run.text, run.sources)
    return {"correct": result.correct, "supported": result.supported, "reason": result.reason}


def _measure(events: Sequence[Event]) -> dict:
    """Taken from the recorded events, like everything else on screen."""
    calls = [event for event in events if isinstance(event, ModelCallEvent) and event.status != "started"]
    finished = [event for event in events if isinstance(event, RunEvent) and event.duration_ms is not None]

    def used(items: Sequence[ModelCallEvent]) -> tuple[int, int]:
        return (
            sum(item.input_tokens.value for item in items),
            sum(item.output_tokens.value for item in items if item.output_tokens),
        )

    sent, written = used(calls)
    return {
        "seconds": round(finished[-1].duration_ms / 1000, 2) if finished else 0,
        "input_tokens": sent,
        "output_tokens": written,
        "helper_tokens": sum(used([call for call in calls if call.step in HELPERS])),
        "model_calls": len(calls),
        "repeated_tool_calls": sum(
            isinstance(event, ToolCallEvent) and "already made" in (event.error or "") for event in events
        ),
    }
