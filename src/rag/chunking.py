"""Four ways to cut a document. Each returns positions, so every chunk can be traced to its source."""

import bisect
import hashlib
import re
from collections.abc import Callable, Sequence

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.events.tokens import estimate_tokens
from src.schemas.rag import Chunk, ChunkingOptions, ChunkingStrategy, SourceDocument

Span = tuple[int, int]
Embed = Callable[[Sequence[str]], np.ndarray]

BREAK_PERCENTILE = 90
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n{2,}")


def chunk_document(
    document: SourceDocument, options: ChunkingOptions, embed: Embed | None = None
) -> tuple[list[Chunk], list[Chunk]]:
    """Return the chunks to search and, for parent-child only, the larger parents."""
    text = document.text
    match options.strategy:
        case ChunkingStrategy.FIXED:
            spans = _fixed(text, options.size, options.overlap)
        case ChunkingStrategy.RECURSIVE:
            spans = _recursive(text, options.size, options.overlap)
        case ChunkingStrategy.SEMANTIC:
            if embed is None:
                raise ValueError("Semantic chunking needs the embedding model.")
            spans = _semantic(text, options.size, embed)
        case ChunkingStrategy.PARENT_CHILD:
            return _parent_child(document, options)
    return [_chunk(document, span, index, options.strategy) for index, span in enumerate(spans)], []


def sentence_spans(text: str) -> list[Span]:
    spans, start = [], 0
    for match in _SENTENCE_END.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    spans.append((start, len(text)))
    return [span for raw in spans if (span := _trim(text, raw))]


def _trim(text: str, span: Span) -> Span | None:
    start, end = span
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _fixed(text: str, size: int, overlap: int) -> list[Span]:
    spans = []
    for start in range(0, len(text), size - overlap):
        if span := _trim(text, (start, min(start + size, len(text)))):
            spans.append(span)
        if start + size >= len(text):
            break
    return spans


def _recursive(text: str, size: int, overlap: int) -> list[Span]:
    """Prefer to cut at paragraphs, then lines, then sentences, then words."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
        add_start_index=True,
    )
    return [
        (piece.metadata["start_index"], piece.metadata["start_index"] + len(piece.page_content))
        for piece in splitter.create_documents([text])
    ]


def _semantic(text: str, size: int, embed: Embed) -> list[Span]:
    """Cut where the meaning changes most between neighbouring groups of three sentences."""
    sentences = [part for span in sentence_spans(text) for part in _cut_long(text, span, size)]
    if len(sentences) < 3:
        return _pack(sentences, set(), size)
    windows = [
        text[sentences[max(0, i - 1)][0] : sentences[min(len(sentences) - 1, i + 1)][1]]
        for i in range(len(sentences))
    ]
    vectors = embed(windows)
    distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(distances, BREAK_PERCENTILE)
    breaks = {i + 1 for i, distance in enumerate(distances) if distance > 0 and distance >= threshold}
    return _pack(sentences, breaks, size)


def _cut_long(text: str, span: Span, size: int) -> list[Span]:
    start, end = span
    if end - start <= size:
        return [span]
    return [(start + a, start + b) for a, b in _fixed(text[start:end], size, 0)]


def _pack(sentences: list[Span], breaks: set[int], size: int) -> list[Span]:
    spans: list[Span] = []
    for index, (start, end) in enumerate(sentences):
        if spans and index not in breaks and end - spans[-1][0] <= size:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def _parent_child(document: SourceDocument, options: ChunkingOptions) -> tuple[list[Chunk], list[Chunk]]:
    """Search small pieces, but answer from the larger passage around them."""
    parents, children = [], []
    for start, end in _recursive(document.text, options.parent_size, 0):
        parent = _chunk(document, (start, end), len(parents), options.strategy)
        parents.append(parent)
        for a, b in _recursive(document.text[start:end], options.size, options.overlap):
            child = _chunk(document, (start + a, start + b), len(children), options.strategy, parent.id)
            children.append(child)
    return children, parents


def _chunk(
    document: SourceDocument,
    span: Span,
    ordinal: int,
    strategy: ChunkingStrategy,
    parent_id: str | None = None,
) -> Chunk:
    start, end = span
    text = document.text[start:end]
    position = bisect.bisect_right([section.start for section in document.sections], start) - 1
    section = document.sections[max(position, 0)]
    kind = "child" if parent_id else "chunk"
    digest = hashlib.sha256(f"{document.id}|{strategy}|{kind}|{start}|{text}".encode()).hexdigest()
    return Chunk(
        id=f"c_{digest[:14]}",
        document_id=document.id,
        document_name=document.name,
        media_type=document.media_type,
        text=text,
        ordinal=ordinal,
        start=start,
        page=section.page,
        heading_path=section.heading_path,
        parent_id=parent_id,
        tokens=estimate_tokens(text),
        strategy=strategy,
    )
