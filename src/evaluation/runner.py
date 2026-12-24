"""Runs the test questions through the real app code, in a background thread, one question at a time."""

import logging
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Literal

from src.config.models import build_model, describe_error
from src.config.settings import Settings
from src.evaluation.dataset import TestQuestion, documents, long_history, questions
from src.evaluation.judge import METRICS, Grade, grade
from src.evaluation.metrics import broken_rules
from src.events.emitter import EventEmitter, RunCancelled
from src.events.model_calls import ModelCaller
from src.events.models import Event, ModelCallEvent, RunEvent
from src.graphs.runner import Run
from src.graphs.session import SessionContext
from src.rag.models import LocalModels
from src.schemas.agents import RunOptions
from src.schemas.context import Frozen
from src.schemas.engineering import ContextSettings
from src.schemas.rag import ADVANCED

logger = logging.getLogger(__name__)

SMALL_WINDOW = 4_000  # tokens, so that the long scripted chat does not fit
OFF = ContextSettings(enabled=False)


@dataclass(frozen=True)
class Arm:
    name: str
    options: RunOptions


@dataclass(frozen=True)
class Comparison:
    title: str
    explanation: str
    arms: tuple[Arm, ...]
    question_ids: tuple[str, ...]
    long_chat: bool = False

    def questions(self) -> list[TestQuestion]:
        return [item for item in questions() if item.id in self.question_ids]


# Memory stays off, so that one question cannot help the next.
COMPARISONS = {
    "rag": Comparison(
        "RAG metrics",
        "The same questions, answered by the fixed RAG pipeline and by the agents.",
        (
            Arm("RAG pipeline", RunOptions(mode="search", search=ADVANCED, memory=False)),
            Arm("Agents", RunOptions(mode="agents", search=ADVANCED, memory=False)),
        ),
        question_ids=("q07", "q14", "q18", "q20", "q21"),
    ),
    "context": Comparison(
        "Context engineering off and on",
        f"Questions at the end of a long chat. With it on, the window must fit in {SMALL_WINDOW:,} tokens.",
        (
            Arm("Off", RunOptions(mode="search", search=ADVANCED, context=OFF, memory=False)),
            Arm(
                "On",
                RunOptions(
                    mode="search",
                    search=ADVANCED,
                    context=ContextSettings(working_limit=SMALL_WINDOW),
                    memory=False,
                ),
            ),
        ),
        question_ids=("q07", "q22", "q23", "q24", "q25"),
        long_chat=True,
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
    grades: dict[str, Grade | None] = {}  # by metric. A metric is missing when its mark did not work
    problems: tuple[str, ...] = ()
    seconds: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0

    def passed(self, metric_id: str) -> bool | None:
        found = self.grades.get(metric_id)
        return found.passed if found else None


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
    cancel: threading.Event = field(default_factory=threading.Event)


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
        fields["problems"] = tuple(broken_rules(question, run.text))
        try:
            fields["grades"] = _grade(evaluation, question, run, session, settings)
        except RunCancelled:
            return None
    return Row(**fields)


def _grade(
    evaluation: Evaluation, question: TestQuestion, run: Run, session: SessionContext, settings: Settings
) -> dict[str, Grade | None]:
    """All metrics at the same time. Marking is kept out of the row's tokens and time."""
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
    with ThreadPoolExecutor(len(METRICS)) as pool:
        waiting = {
            metric.id: pool.submit(grade, caller, metric, question, run.text, run.sources)
            for metric in METRICS
        }
    grades = {}
    for name, result in waiting.items():
        try:
            grades[name] = result.result()
        except RunCancelled:
            raise
        except Exception as error:  # one failed mark must not lose the others
            logger.warning("%s was not marked: %s", name, type(error).__name__)
    return grades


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
        "model_calls": len(calls),
    }
