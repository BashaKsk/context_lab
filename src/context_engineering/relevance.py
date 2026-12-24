"""How closely texts are related, by meaning when the local model is there and by words when it is not."""

import re
from collections.abc import Sequence

import numpy as np

from src.rag.indexing import keywords
from src.rag.models import Embedder

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def relevance(question: str, texts: Sequence[str], embedder: Embedder | None) -> list[float]:
    """One score per text. Cosine similarity, or the share of the question's words that appear."""
    if not texts:
        return []
    if embedder:
        return [float(score) for score in embedder.documents(list(texts)) @ embedder.query(question)]
    wanted = set(keywords(question))
    if not wanted:
        return [1.0] * len(texts)
    return [len(wanted & set(keywords(text))) / len(wanted) for text in texts]


def word_overlap(a: str, b: str) -> float:
    first, second = set(keywords(a)), set(keywords(b))
    return len(first & second) / len(first | second) if first or second else 0.0


def numbers(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def similarity_matrix(texts: Sequence[str], embedder: Embedder | None) -> np.ndarray:
    if embedder:
        vectors = embedder.documents(list(texts))
        return vectors @ vectors.T
    size = len(texts)
    result = np.eye(size, dtype="float32")
    for i in range(size):
        for j in range(i + 1, size):
            result[i, j] = result[j, i] = word_overlap(texts[i], texts[j])
    return result
