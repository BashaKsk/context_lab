"""Scores that need no AI, and how rows are averaged."""

import math
from collections.abc import Sequence
from statistics import median

from src.evaluation.dataset import TestQuestion
from src.schemas.context import Frozen


class RetrievalScore(Frozen):
    hit: float  # 1 if any passage held a phrase we looked for
    reciprocal_rank: float
    precision: float  # the share of passages that held one
    found: float  # the share of the phrases that were found


def _plain(text: str) -> str:
    return " ".join(text.lower().split())


def score_retrieval(evidence: Sequence[str], passages: Sequence[str]) -> RetrievalScore | None:
    """None when the question has no evidence to find."""
    if not evidence:
        return None
    phrases, texts = [_plain(item) for item in evidence], [_plain(item) for item in passages]
    useful = [any(phrase in text for phrase in phrases) for text in texts]
    first = next((rank for rank, is_useful in enumerate(useful, 1) if is_useful), None)
    return RetrievalScore(
        hit=float(first is not None),
        reciprocal_rank=1 / first if first else 0.0,
        precision=sum(useful) / len(useful) if useful else 0.0,
        found=sum(any(phrase in text for text in texts) for phrase in phrases) / len(phrases),
    )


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


def middle(values: Sequence[float]) -> float | None:
    return median(values) if values else None


def percentile(values: Sequence[float], share: float) -> float | None:
    """The nearest-rank method: an answer that really occurred, not one in between."""
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(share * len(values)) - 1)]


def likely_range(successes: float, total: int) -> tuple[float, float] | None:
    """The 95% Wilson interval. With few questions it is wide, and that is the point of showing it."""
    if not total:
        return None
    z, share = 1.96, successes / total
    centre = share + z * z / (2 * total)
    spread = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)
