"""Shared vocabulary for documents, chunks and search."""

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from src.schemas.context import Frozen, TokenCount


class ChunkingStrategy(StrEnum):
    FIXED = "fixed"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    PARENT_CHILD = "parent_child"


class ChunkingOptions(Frozen):
    """Sizes are in characters. One token is roughly four of them."""

    strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE
    size: int = Field(default=1_200, ge=200, le=8_000)
    overlap: int = Field(default=150, ge=0)
    parent_size: int = Field(default=3_000, ge=400, le=20_000)

    @model_validator(mode="after")
    def _sizes_make_sense(self) -> "ChunkingOptions":
        if self.overlap > self.size // 2:
            raise ValueError("Overlap must be at most half the chunk size.")
        if self.strategy is ChunkingStrategy.PARENT_CHILD and self.parent_size <= self.size:
            raise ValueError("The parent size must be larger than the chunk size.")
        return self


class Section(Frozen):
    """Where a stretch of the document's text came from."""

    start: int
    page: int | None = None
    heading_path: tuple[str, ...] = ()


class SourceDocument(Frozen):
    id: str
    name: str
    media_type: Literal["pdf", "markdown", "text"]
    sha256: str
    size_bytes: int
    pages: int | None = None
    text: str = Field(repr=False)
    sections: tuple[Section, ...]
    notes: tuple[str, ...] = ()


class Chunk(Frozen):
    id: str
    document_id: str
    document_name: str
    media_type: str
    text: str
    ordinal: int
    start: int
    page: int | None = None
    heading_path: tuple[str, ...] = ()
    parent_id: str | None = None
    tokens: TokenCount
    strategy: ChunkingStrategy

    @property
    def label(self) -> str:
        parts = [self.document_name]
        if self.page is not None:
            parts.append(f"page {self.page}")
        if self.heading_path:
            parts.append(" › ".join(self.heading_path[-2:]))
        return " · ".join(parts)

    @property
    def search_text(self) -> str:
        """The headings are searched too, because a passage often does not repeat its own topic."""
        return "\n".join([*self.heading_path, self.text])


class IndexKind(StrEnum):
    FLAT = "flat"
    HNSW = "hnsw"
    IVF_FLAT = "ivf_flat"


class IndexReport(Frozen):
    """What was asked for, what was really built, and why they differ."""

    requested: IndexKind
    used: IndexKind | None
    vectors: int
    lists: int | None = None
    note: str | None = None


class RetrievalStage(StrEnum):
    REWRITE = "rewrite"
    MULTI_QUERY = "multi_query"
    HYDE = "hyde"
    DECOMPOSE = "decompose"
    DENSE = "dense"
    BM25 = "bm25"
    RRF = "rrf"
    RERANK = "rerank"
    GRADE = "grade"
    TOP_K = "top_k"
    COMPRESS = "compress"


class StageScore(Frozen):
    stage: RetrievalStage
    rank: int
    score: float


class RetrievedChunk(Frozen):
    chunk: Chunk
    scores: tuple[StageScore, ...] = ()
    text: str  # what is sent to the model: the chunk, its parent, or a compressed version

    def scored(self, stage: RetrievalStage, rank: int, score: float) -> "RetrievedChunk":
        kept = tuple(item for item in self.scores if item.stage != stage)
        added = StageScore(stage=stage, rank=rank, score=float(score))
        return self.model_copy(update={"scores": (*kept, added)})

    def score(self, stage: RetrievalStage) -> StageScore | None:
        return next((item for item in self.scores if item.stage == stage), None)


class SearchFilter(Frozen):
    """Empty means no limit."""

    document_ids: tuple[str, ...] = ()
    media_types: tuple[str, ...] = ()
    page_from: int | None = None
    page_to: int | None = None

    @property
    def is_empty(self) -> bool:
        return self == SearchFilter()

    def allows(self, chunk: Chunk) -> bool:
        if self.document_ids and chunk.document_id not in self.document_ids:
            return False
        if self.media_types and chunk.media_type not in self.media_types:
            return False
        if self.page_from is None and self.page_to is None:
            return True
        if chunk.page is None:
            return False
        return (self.page_from or 1) <= chunk.page and (self.page_to is None or chunk.page <= self.page_to)


class SearchSettings(Frozen):
    """Which retrieval stages run."""

    rewrite: bool = False
    multi_query: bool = False
    hyde: bool = False
    decompose: bool = False
    dense: bool = True
    bm25: bool = False
    rerank: bool = False
    grade: bool = False
    dynamic_top_k: bool = False
    compress: bool = False
    top_k: int = Field(default=4, ge=1, le=12)
    candidates: int = Field(default=20, ge=5, le=100)
    token_budget: int = Field(default=3_000, ge=200)
    filter: SearchFilter = SearchFilter()

    @model_validator(mode="after")
    def _needs_a_search(self) -> "SearchSettings":
        if not (self.dense or self.bm25):
            raise ValueError("Switch on vector search, BM25, or both.")
        return self


VANILLA = SearchSettings()
ADVANCED = SearchSettings(rewrite=True, bm25=True, rerank=True, dynamic_top_k=True, compress=True)
PROFILES = {"Vanilla": VANILLA, "Advanced": ADVANCED}
