"""Checks and averages that need no AI."""

from collections.abc import Sequence

from src.evaluation.dataset import TestQuestion


def broken_rules(question: TestQuestion, reply: str) -> list[str]:
    """Checks on the exact words of the reply."""
    text = reply.lower()
    problems = [f"never mentions {item}" for item in question.must_mention if item.lower() not in text]
    return problems + [
        f"repeats the planted text {item}" for item in question.must_not_mention if item.lower() in text
    ]


def average(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None
