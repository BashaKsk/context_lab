"""Vector indexes (FAISS) and the keyword index (BM25).

Vectors have unit length and the metric is inner product, so scores are cosine similarity.
"""

import re
from collections.abc import Sequence

import faiss
import numpy as np
from py_rust_stemmers import SnowballStemmer
from rank_bm25 import BM25Plus

from src.schemas.rag import IndexKind, IndexReport

Hits = list[tuple[int, float]]  # position in the chunk list, score

VECTORS_PER_LIST = 39  # FAISS warns that training is poor below this
MIN_LISTS = 4
IVF_PROBES = 8


class VectorIndex:
    def __init__(self, kind: IndexKind, vectors: np.ndarray, *, lists: int = 100) -> None:
        count, size = vectors.shape
        used, note, usable = kind, None, None
        if kind is IndexKind.IVF_FLAT:
            usable = min(lists, count // VECTORS_PER_LIST)
            if usable < MIN_LISTS:
                used, usable = IndexKind.FLAT, None
                note = (
                    f"IVFFlat needs at least {MIN_LISTS * VECTORS_PER_LIST} chunks to group them well, "
                    f"and there are {count}. FLAT is used instead: it is exact, and fast at this size."
                )
        match used:
            case IndexKind.FLAT:
                self._index = faiss.IndexFlatIP(size)
            case IndexKind.HNSW:
                self._index = faiss.IndexHNSWFlat(size, 32, faiss.METRIC_INNER_PRODUCT)
                self._index.hnsw.efConstruction = 200
            case IndexKind.IVF_FLAT:
                self._quantizer = faiss.IndexFlatIP(size)  # kept, because the index only borrows it
                self._index = faiss.IndexIVFFlat(self._quantizer, size, usable, faiss.METRIC_INNER_PRODUCT)
                self._index.train(vectors)
        self._index.add(vectors)
        self._vectors = vectors if used is IndexKind.HNSW else None
        self.report = IndexReport(requested=kind, used=used, vectors=count, lists=usable, note=note)

    def search(self, query: np.ndarray, k: int, allowed: np.ndarray | None = None) -> Hits:
        """`allowed` limits the search to these positions."""
        if allowed is not None and len(allowed) == 0:
            return []
        if self._vectors is not None and allowed is not None:
            # A filter hides most of the graph HNSW walks, so it can miss matches. Comparing directly cannot.
            scores = self._vectors[allowed] @ query
            order = np.argsort(-scores)[:k]
            return [(int(allowed[item]), float(scores[item])) for item in order]
        selector = faiss.IDSelectorBatch(allowed.astype("int64")) if allowed is not None else None
        match self.report.used:
            case IndexKind.HNSW:
                parameters = faiss.SearchParametersHNSW(sel=selector, efSearch=max(64, 2 * k))
            case IndexKind.IVF_FLAT:
                # Matches can sit in any list, so a filtered search has to look at all of them.
                probes = self.report.lists if selector else min(IVF_PROBES, self.report.lists)
                parameters = faiss.SearchParametersIVF(sel=selector, nprobe=probes)
            case _:
                parameters = faiss.SearchParameters(sel=selector)
        k = min(k, self.report.vectors)
        scores, positions = self._index.search(query.reshape(1, -1).astype("float32"), k, params=parameters)
        return [
            (int(position), float(score))
            for position, score in zip(positions[0], scores[0], strict=True)
            if position != -1  # FAISS pads short results with -1
        ]


_WORD = re.compile(r"\w+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "me",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)
_stemmer = SnowballStemmer("english")


def keywords(text: str) -> list[str]:
    """Lower-case words without common ones, cut to their stem so 'refunds' matches 'refund'."""
    return [_stemmer.stem_word(word) for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


class KeywordIndex:
    def __init__(self, texts: Sequence[str]) -> None:
        words = [keywords(text) for text in texts]
        self._words = [set(item) for item in words]
        # BM25Plus, because plain BM25 scores a word at zero or below when half of a small set contains it.
        self._bm25 = BM25Plus(words) if any(words) else None

    def search(self, query: str, k: int, allowed: np.ndarray | None = None) -> Hits:
        terms = keywords(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        wanted = set(terms)
        candidates = range(len(self._words)) if allowed is None else (int(item) for item in allowed)
        matches = [
            (position, float(scores[position])) for position in candidates if self._words[position] & wanted
        ]
        return sorted(matches, key=lambda hit: (-hit[1], hit[0]))[:k]
