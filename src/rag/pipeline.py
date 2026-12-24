"""Runs the chosen search stages in order and records what each one did.

A stage that cannot run is recorded as skipped, with the reason, and the search goes on without it.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from src.events.emitter import EventEmitter, RunCancelled, Span
from src.events.model_calls import ModelCaller
from src.events.models import RetrievalEvent, StageHit
from src.events.tokens import estimate_tokens
from src.rag import query as query_tools
from src.rag.indexing import Hits
from src.rag.knowledge import Corpus
from src.rag.models import LocalModels
from src.rag.ranking import choose_top_k, compress, reciprocal_rank_fusion
from src.schemas.rag import RetrievalStage as Stage
from src.schemas.rag import RetrievedChunk, SearchSettings

logger = logging.getLogger(__name__)

HITS_IN_EVENT = 20
NEEDS_MODEL = "Needs a real AI model. The offline demo cannot do this."
NEEDS_EMBEDDING = "The embedding model is not downloaded. You can download it on the Retrieval page."
NEEDS_RERANKER = "The reranking model is not downloaded. You can download it on the Retrieval page."


@dataclass
class _Search:
    question: str
    history: Sequence[str]
    queries: list[str]
    invented_passage: str | None = None
    rankings: list[list[int]] = field(default_factory=list)
    found: dict[int, RetrievedChunk] = field(default_factory=dict)
    ordered: list[RetrievedChunk] = field(default_factory=list)


class RetrievalPipeline:
    def __init__(
        self,
        corpus: Corpus,
        models: LocalModels,
        settings: SearchSettings,
        emitter: EventEmitter,
        caller: ModelCaller | None = None,
        check_cancelled: Callable[[], None] = lambda: None,
    ) -> None:
        self._corpus = corpus
        self._models = models
        self._settings = settings
        self._emitter = emitter
        self._caller = caller if caller and not caller.is_demo else None
        self._check_cancelled = check_cancelled

    def run(self, question: str, history: Sequence[str] = ()) -> list[RetrievedChunk]:
        """The passages to show the model, best first."""
        search = _Search(question=question, history=history, queries=[question])
        self._improve_question(search)
        self._find(search)
        self._fuse(search)
        if self._settings.rerank:
            self._rerank(search)
        if self._settings.grade:
            self._grade(search)
        self._cut(search)
        if self._settings.compress:
            self._compress(search)
        return search.ordered

    # Before searching

    def _improve_question(self, search: _Search) -> None:
        wanted = self._settings
        if wanted.rewrite:
            self._ask(Stage.REWRITE, search, self._rewrite)
        if wanted.decompose:
            self._ask(Stage.DECOMPOSE, search, self._decompose)
        if wanted.multi_query:
            self._ask(Stage.MULTI_QUERY, search, self._multi_query)
        if wanted.hyde:
            if self._corpus.vectors is None or not wanted.dense:
                self._skip(
                    Stage.HYDE, "Only vector search can use an invented passage, and it is not running."
                )
            else:
                self._ask(Stage.HYDE, search, self._hyde)

    def _ask(
        self, stage: Stage, search: _Search, work: Callable[[_Search], tuple[tuple[str, ...], str]]
    ) -> None:
        if self._caller is None:
            self._skip(stage, NEEDS_MODEL)
            return
        with self._stage(stage) as span:
            self._guard(span, lambda: work(search))

    def _guard(self, span: Span, work: Callable[[], tuple[tuple[str, ...], str]]) -> None:
        """A failed helper call must not stop the search: record it and carry on."""
        try:
            queries, explanation = work()
        except RunCancelled:
            raise
        except Exception as error:
            logger.warning("search step failed: %s", type(error).__name__)
            span.finish(
                "failed",
                error=type(error).__name__,
                explanation="The model call did not work, so the search went on without this step.",
            )
        else:
            span.finish(queries=queries, explanation=explanation)

    def _rewrite(self, search: _Search) -> tuple[tuple[str, ...], str]:
        search.queries = [query_tools.rewrite(self._caller, search.question, search.history)]
        return tuple(search.queries), f"Searching for: {search.queries[0]}"

    def _decompose(self, search: _Search) -> tuple[tuple[str, ...], str]:
        parts = query_tools.decompose(self._caller, search.queries[0])
        search.queries = list(dict.fromkeys([*search.queries, *parts]))
        return tuple(parts), f"Split into {len(parts)} smaller questions."

    def _multi_query(self, search: _Search) -> tuple[tuple[str, ...], str]:
        more = query_tools.variants(self._caller, search.queries[0])
        search.queries = list(dict.fromkeys([*search.queries, *more]))
        return tuple(more), f"Added {len(more)} other wordings."

    def _hyde(self, search: _Search) -> tuple[tuple[str, ...], str]:
        search.invented_passage = query_tools.hypothetical_passage(self._caller, search.queries[0])
        return (
            search.invented_passage,
        ), "Wrote an invented passage to search with. It is never used as a source."

    # Searching

    def _find(self, search: _Search) -> None:
        wanted = self._settings
        allowed = self._corpus.allowed(wanted.filter)
        embedder = self._models.embedder() if self._corpus.vectors else None
        if wanted.dense and embedder is None:
            self._skip(Stage.DENSE, NEEDS_EMBEDDING)
        elif wanted.dense:
            queries = [*search.queries, *([search.invented_passage] if search.invented_passage else [])]
            with self._stage(Stage.DENSE, queries=tuple(queries)) as span:
                lists = []
                for text in queries:
                    # An invented passage is compared as a document, because it imitates one.
                    is_passage = text == search.invented_passage
                    vector = embedder.documents([text])[0] if is_passage else embedder.query(text)
                    lists.append(self._corpus.vectors.search(vector, wanted.candidates, allowed))
                self._record(search, Stage.DENSE, lists, span, allowed)
        # Without vectors, keyword search takes over, so a question still gets an answer.
        if wanted.bm25 or embedder is None:
            with self._stage(Stage.BM25, queries=tuple(search.queries)) as span:
                lists = [
                    self._corpus.keywords.search(text, wanted.candidates, allowed) for text in search.queries
                ]
                self._record(search, Stage.BM25, lists, span, allowed)

    def _record(self, search: _Search, stage: Stage, lists: list[Hits], span: Span, allowed) -> None:
        best: dict[int, float] = {}
        for hits in lists:
            for position, score in hits:
                best[position] = max(score, best.get(position, score))
        for rank, (position, score) in enumerate(sorted(best.items(), key=lambda item: -item[1]), 1):
            chunk = self._corpus.chunks[position]
            item = search.found.get(position) or RetrievedChunk(chunk=chunk, text=chunk.text)
            search.found[position] = item.scored(stage, rank, score)
        search.rankings += [[position for position, _ in hits] for hits in lists if hits]
        searched = len(self._corpus.chunks) if allowed is None else len(allowed)
        found = sorted(
            (item for item in search.found.values() if item.score(stage)), key=lambda i: i.score(stage).rank
        )
        what = f"the {self._corpus.report.used.upper()} index" if stage is Stage.DENSE else "keywords"
        span.finish(
            candidates_in=searched,
            candidates_out=len(found),
            hits=self._hits(found, stage),
            explanation=f"Searched {searched:,} chunks with {what} and found {len(found)}.",
        )

    def _fuse(self, search: _Search) -> None:
        if len(search.rankings) < 2:
            order = search.rankings[0] if search.rankings else []
            search.ordered = [search.found[position] for position in order]
            return
        with self._stage(Stage.RRF, candidates_in=len(search.found)) as span:
            fused = reciprocal_rank_fusion(search.rankings)[: self._settings.candidates]
            search.ordered = [
                search.found[position].scored(Stage.RRF, rank, score)
                for rank, (position, score) in enumerate(fused, 1)
            ]
            span.finish(
                candidates_out=len(fused),
                hits=self._hits(search.ordered, Stage.RRF),
                explanation=f"Merged {len(search.rankings)} result lists by rank.",
            )

    # After searching

    def _rerank(self, search: _Search) -> None:
        reranker = self._models.reranker()
        if reranker is None:
            self._skip(Stage.RERANK, NEEDS_RERANKER)
            return
        if not search.ordered:
            return
        with self._stage(Stage.RERANK, candidates_in=len(search.ordered)) as span:
            scores = reranker.scores(search.queries[0], [item.chunk.search_text for item in search.ordered])
            ranked = sorted(zip(search.ordered, scores, strict=True), key=lambda pair: -pair[1])
            search.ordered = [item.scored(Stage.RERANK, rank, s) for rank, (item, s) in enumerate(ranked, 1)]
            span.finish(
                candidates_out=len(ranked),
                hits=self._hits(search.ordered, Stage.RERANK),
                explanation="A second model read each result next to the question and re-ordered them.",
            )

    def _grade(self, search: _Search) -> None:
        if self._caller is None:
            self._skip(Stage.GRADE, NEEDS_MODEL)
            return
        if not search.ordered:
            return

        def work() -> tuple[tuple[str, ...], str]:
            values = {"relevant": 1.0, "partly": 0.5, "not_relevant": 0.0}
            grades = query_tools.grade(self._caller, search.question, search.ordered)
            # A passage without a grade is kept: losing evidence is worse than keeping too much.
            kept = [
                item.scored(Stage.GRADE, rank + 1, values[grades.get(rank, "relevant")])
                for rank, item in enumerate(search.ordered)
                if grades.get(rank) != "not_relevant"
            ]
            dropped = len(search.ordered) - len(kept)
            search.ordered = kept
            return (), f"Judged {len(grades)} results and dropped {dropped} as not relevant."

        with self._stage(Stage.GRADE, candidates_in=len(search.ordered)) as span:
            self._guard(span, work)

    def _cut(self, search: _Search) -> None:
        if not self._settings.dynamic_top_k:
            search.ordered = self._with_parents(search.ordered)[: self._settings.top_k]
            return
        if not search.ordered:
            return
        with self._stage(Stage.TOP_K, candidates_in=len(search.ordered)) as span:
            found = self._with_parents(search.ordered)
            ranked_by = [[s for s in item.scores if s.stage is not Stage.GRADE][-1] for item in found]
            scores = [score.score for score in ranked_by]
            tokens = [estimate_tokens(item.text).value for item in found]
            count, reason = choose_top_k(scores, tokens, self._settings.token_budget)
            search.ordered = found[:count]
            span.finish(
                candidates_out=count,
                hits=self._hits(search.ordered, ranked_by[0].stage),
                explanation=f"Kept {count} of {len(found)}. {reason}",
            )

    def _with_parents(self, found: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Swap each small chunk for the larger passage around it, once per passage."""
        seen, result = set(), []
        for item in found:
            parent = self._corpus.parents.get(item.chunk.parent_id) if item.chunk.parent_id else None
            key = parent.id if parent else item.chunk.id
            if key not in seen:
                seen.add(key)
                result.append(item.model_copy(update={"text": parent.text}) if parent else item)
        return result

    def _compress(self, search: _Search) -> None:
        if not search.ordered:
            return
        with self._stage(Stage.COMPRESS, candidates_in=len(search.ordered)) as span:
            embedder = self._models.embedder()
            before = sum(estimate_tokens(item.text).value for item in search.ordered)
            search.ordered = [
                item.model_copy(update={"text": compress(search.question, item.text, embedder)})
                for item in search.ordered
            ]
            after = sum(estimate_tokens(item.text).value for item in search.ordered)
            how = "closest in meaning to" if embedder else "that share words with"
            span.finish(
                candidates_out=len(search.ordered),
                explanation=f"Kept the sentences {how} the question: ~{before:,} tokens became ~{after:,}.",
            )

    # Recording

    def _stage(self, stage: Stage, **fields):
        self._check_cancelled()
        return self._emitter.span(RetrievalEvent, stage.value, stage=stage, explanation="Running", **fields)

    def _skip(self, stage: Stage, reason: str) -> None:
        self._emitter.point(RetrievalEvent, stage.value, status="skipped", stage=stage, explanation=reason)

    @staticmethod
    def _hits(found: Sequence[RetrievedChunk], stage: Stage) -> tuple[StageHit, ...]:
        return tuple(
            StageHit(chunk_id=item.chunk.id, label=item.chunk.label, rank=score.rank, score=score.score)
            for item in found[:HITS_IN_EVENT]
            if (score := item.score(stage))
        )
