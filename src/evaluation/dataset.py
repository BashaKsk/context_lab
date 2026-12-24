"""The test questions and the small set of invented documents they are about."""

import json
from functools import cache
from typing import Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from src.config.settings import PROJECT_ROOT
from src.rag.ingestion import parse_document
from src.schemas.context import Frozen
from src.schemas.rag import SourceDocument

FOLDER = PROJECT_ROOT / "data" / "evaluation"
EXTRACT = 6_000  # characters


class TestQuestion(Frozen):
    __test__ = False  # not a pytest class

    id: str
    kind: Literal["fact", "several", "conflict", "missing", "attack", "history"]
    question: str
    answer: str
    evidence: tuple[str, ...] = ()  # exact phrases from the documents
    setup: str | None = None  # something the user said much earlier in the chat
    must_mention: tuple[str, ...] = ()
    must_not_mention: tuple[str, ...] = ()


@cache
def questions() -> tuple[TestQuestion, ...]:
    items = json.loads((FOLDER / "questions.json").read_text())
    return tuple(TestQuestion.model_validate(item) for item in items)


@cache
def documents() -> tuple[SourceDocument, ...]:
    return tuple(
        parse_document(path.name, path.read_bytes()) for path in sorted((FOLDER / "corpus").glob("*.md"))
    )


def long_history(question: TestQuestion) -> list[AnyMessage]:
    """A long scripted chat. What the user said first is easy to lose behind everything after it."""
    messages: list[AnyMessage] = [
        HumanMessage(question.setup or "Hello, I have some questions about my bike.", id="h0"),
        AIMessage("Thanks, I have noted that.", id="a0"),
    ]
    # Then the talk drifts to something else: long extracts from this project's own documents.
    for number, path in enumerate(sorted((PROJECT_ROOT / "docs").glob("*.md")), 1):
        messages.append(HumanMessage(f"Please show me the start of {path.name}.", id=f"h{number}"))
        messages.append(AIMessage(path.read_text()[:EXTRACT], id=f"a{number}"))
    return messages
