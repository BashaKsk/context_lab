"""The arithmetic behind ranking: fusion, how many results to keep, and shortening text."""

import math
from collections.abc import Hashable, Sequence

import numpy as np

from src.events.tokens import estimate_tokens
from src.rag.chunking import sentence_spans
from src.rag.indexing import keywords
from src.rag.models import Embedder

RRF_K = 60
MIN_RESULTS = 2
MAX_RESULTS = 12
SHARP_DROP = 0.35  # share of the whole score range
GAP = " […] "


def reciprocal_rank_fusion[Key: Hashable](
    rankings: Sequence[Sequence[Key]], k: int = RRF_K
) -> list[tuple[Key, float]]:
    """Add 1 / (k + rank) from every list. Only ranks count, so different kinds of score can be mixed."""
    totals: dict[Key, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            totals[key] = totals.get(key, 0) + 1 / (k + rank)
    return sorted(totals.items(), key=lambda item: -item[1])


def choose_top_k(scores: Sequence[float], tokens: Sequence[int], budget: int) -> tuple[int, str]:
    """How many results to keep, best first, and why."""
    if len(scores) <= MIN_RESULTS:
        return len(scores), "Kept all, because there were so few."
    spread = scores[0] - scores[-1]
    used = 0
    for index, count in enumerate(tokens):
        if index >= MIN_RESULTS:
            if index == MAX_RESULTS:
                return index, f"Stopped at the maximum of {MAX_RESULTS}."
            if used + count > budget:
                return index, f"Stopped at {used:,} tokens, to stay within the budget of {budget:,}."
            if spread > 0 and (scores[index - 1] - scores[index]) / spread >= SHARP_DROP:
                return index, f"Stopped after {index}, where the score drops sharply."
        used += count
    return len(scores), "Kept all, because no score dropped sharply and the budget was not reached."


def compress(question: str, text: str, embedder: Embedder | None) -> str:
    """Keep the sentences that relate to the question. They are copied, never reworded."""
    sentences = [text[start:end] for start, end in sentence_spans(text)]
    if len(sentences) < 4:
        return text
    if embedder:
        similarity = embedder.documents(sentences) @ embedder.query(question)
        keep = set(np.argsort(-similarity)[: math.ceil(len(sentences) / 2)].tolist())
    else:
        wanted = set(keywords(question))
        keep = {i for i, sentence in enumerate(sentences) if wanted & set(keywords(sentence))}
    if not keep:
        return text
    parts, previous = [], -1
    for index in sorted(keep):
        if index != previous + 1:
            parts.append(GAP)
        elif parts:
            parts.append(" ")
        parts.append(sentences[index])
        previous = index
    if previous != len(sentences) - 1:
        parts.append(GAP)
    shorter = "".join(parts).strip()
    return shorter if estimate_tokens(shorter).value < estimate_tokens(text).value else text
