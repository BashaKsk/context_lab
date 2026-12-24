"""One session's documents, kept in memory and ready to search."""

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from src.rag.chunking import chunk_document
from src.rag.indexing import KeywordIndex, VectorIndex
from src.rag.models import LocalModels
from src.schemas.rag import (
    Chunk,
    ChunkingOptions,
    ChunkingStrategy,
    IndexKind,
    IndexReport,
    SearchFilter,
    SourceDocument,
)

Progress = Callable[[float], None]
EMBED_STEP = 64


class KnowledgeLimitError(Exception):
    """The session's limit is reached. The message is written for the user."""


@dataclass(frozen=True)
class Corpus:
    """A finished, unchanging set of chunks and indexes. A run keeps the one it started with."""

    documents: tuple[SourceDocument, ...] = ()
    chunks: tuple[Chunk, ...] = ()
    parents: Mapping[str, Chunk] = field(default_factory=lambda: MappingProxyType({}))
    keywords: KeywordIndex | None = None
    vectors: VectorIndex | None = None
    report: IndexReport | None = None

    def allowed(self, limit: SearchFilter) -> np.ndarray | None:
        if limit.is_empty:
            return None
        return np.array([i for i, chunk in enumerate(self.chunks) if limit.allows(chunk)], dtype="int64")

    def find(self, chunk_id: str) -> Chunk | None:
        return next((chunk for chunk in self.chunks if chunk.id == chunk_id), None)


class KnowledgeBase:
    """Builds a new Corpus for every change and swaps it in when it is ready.

    Rebuilding also covers removing documents, which HNSW indexes cannot do.
    """

    def __init__(self, models: LocalModels, *, max_bytes: int, max_chunks: int) -> None:
        self._models = models
        self._max_bytes = max_bytes
        self._max_chunks = max_chunks
        self._lock = threading.Lock()
        self._vectors: dict[str, np.ndarray] = {}  # by chunk id, so unchanged chunks are not embedded again
        self.options = ChunkingOptions()
        self.index_kind = IndexKind.FLAT
        self.corpus = Corpus()

    def add(self, documents: Sequence[SourceDocument], progress: Progress | None = None) -> None:
        known = {document.id for document in self.corpus.documents}
        new = [document for document in documents if document.id not in known]
        if new:
            self._build((*self.corpus.documents, *new), self.options, self.index_kind, progress)

    def remove(self, document_id: str) -> None:
        kept = tuple(item for item in self.corpus.documents if item.id != document_id)
        self._build(kept, self.options, self.index_kind)

    def configure(self, options: ChunkingOptions, kind: IndexKind, progress: Progress | None = None) -> None:
        self._build(self.corpus.documents, options, kind, progress)

    def refresh(self, progress: Progress | None = None) -> None:
        """Rebuild, for example after the embedding model was downloaded."""
        self.configure(self.options, self.index_kind, progress)

    def preview(self, document: SourceDocument, options: ChunkingOptions) -> list[Chunk]:
        """Cut one document without storing the result."""
        return chunk_document(document, options, self._embed_function())[0]

    def _embed_function(self):
        embedder = self._models.embedder()
        return embedder.documents if embedder else None

    def _build(
        self,
        documents: tuple[SourceDocument, ...],
        options: ChunkingOptions,
        kind: IndexKind,
        progress: Progress | None = None,
    ) -> None:
        with self._lock:
            if sum(document.size_bytes for document in documents) > self._max_bytes:
                raise KnowledgeLimitError(
                    f"A session can hold {self._max_bytes // 1_000_000} MB of files. Remove one first."
                )
            embed = self._embed_function()
            if options.strategy is ChunkingStrategy.SEMANTIC and embed is None:
                raise KnowledgeLimitError("Semantic chunking needs the embedding model. Download it first.")
            chunks: list[Chunk] = []
            parents: dict[str, Chunk] = {}
            for document in documents:
                pieces, larger = chunk_document(document, options, embed)
                chunks += pieces
                parents |= {parent.id: parent for parent in larger}
                if len(chunks) > self._max_chunks:
                    raise KnowledgeLimitError(
                        f"This would make more than {self._max_chunks:,} chunks, the limit for one session. "
                        "Use larger chunks or fewer documents."
                    )
            vectors, report = self._index(chunks, kind, embed, progress)
            self.corpus = Corpus(
                documents=documents,
                chunks=tuple(chunks),
                parents=MappingProxyType(parents),
                keywords=KeywordIndex([chunk.search_text for chunk in chunks]) if chunks else None,
                vectors=vectors,
                report=report,
            )
            self.options, self.index_kind = options, kind

    def _index(self, chunks, kind, embed, progress) -> tuple[VectorIndex | None, IndexReport | None]:
        if not chunks:
            self._vectors = {}
            return None, None
        if embed is None:
            note = "No vector index: the embedding model is not downloaded. Keyword search works without it."
            return None, IndexReport(requested=kind, used=None, vectors=0, note=note)
        todo = [chunk for chunk in chunks if chunk.id not in self._vectors]
        fresh: dict[str, np.ndarray] = {}
        for start in range(0, len(todo), EMBED_STEP):
            batch = todo[start : start + EMBED_STEP]
            rows = embed([chunk.search_text for chunk in batch])
            fresh |= {chunk.id: row for chunk, row in zip(batch, rows, strict=True)}
            if progress:
                progress(min(1.0, (start + len(batch)) / len(todo)))
        known = self._vectors | fresh
        self._vectors = {chunk.id: known[chunk.id] for chunk in chunks}
        index = VectorIndex(kind, np.stack([self._vectors[chunk.id] for chunk in chunks]))
        return index, index.report
