import numpy as np
import pytest

from src.rag.indexing import KeywordIndex, VectorIndex
from src.rag.knowledge import KnowledgeBase, KnowledgeLimitError
from src.rag.models import LocalModels, unit_rows
from src.rag.ranking import choose_top_k, compress, reciprocal_rank_fusion
from src.schemas.rag import ChunkingOptions, IndexKind, SearchFilter
from tests.rag.helpers import WordEmbedder, fake_models, markdown

RANDOM = np.random.default_rng(7)


def vectors(count, size=32):
    """Grouped like real text, where many passages share a topic."""
    centres = RANDOM.normal(size=(20, size))
    return unit_rows(centres[RANDOM.integers(0, 20, count)] + 0.5 * RANDOM.normal(size=(count, size)))


@pytest.mark.parametrize(
    "count, used, lists",
    [
        (10, "flat", None),
        (100, "flat", None),
        (155, "flat", None),
        (156, "ivf_flat", 4),
        (700, "ivf_flat", 17),
    ],
)
def test_ivf_falls_back_to_flat_when_there_is_too_little_to_group(count, used, lists):
    index = VectorIndex(IndexKind.IVF_FLAT, vectors(count))
    assert (index.report.used, index.report.lists) == (used, lists)
    assert (index.report.note is not None) == (used == "flat")


@pytest.mark.parametrize("kind", list(IndexKind))
def test_search_finds_the_vector_itself_and_respects_filters(kind):
    data = vectors(400)
    index = VectorIndex(kind, data)
    assert index.search(data[42], 5)[0][0] == 42
    allowed = np.array([3, 77, 150, 288, 399])
    assert {position for position, _ in index.search(data[42], 5, allowed)} == set(allowed.tolist())
    assert index.search(data[42], 5, np.array([], dtype="int64")) == []


def test_hnsw_finds_at_least_90_percent_of_the_exact_top_10():
    data = vectors(3000, 128)
    flat, hnsw = VectorIndex(IndexKind.FLAT, data), VectorIndex(IndexKind.HNSW, data)
    found = 0
    for query in vectors(50, 128):
        exact = {position for position, _ in flat.search(query, 10)}
        found += len(exact & {position for position, _ in hnsw.search(query, 10)})
    assert found / 500 >= 0.9


def test_keyword_search_matches_word_forms_and_ignores_common_words():
    index = KeywordIndex(["Refunds take five days", "The office is closed", "We ship worldwide"])
    assert [position for position, _ in index.search("how is a refund made", 5)] == [0]
    assert index.search("the and of", 5) == []
    assert index.search("refund", 5, np.array([1, 2])) == []


def test_keyword_search_works_with_a_single_text():
    assert KeywordIndex(["only refunds here"]).search("refund", 3)[0][1] > 0


def test_rrf_matches_a_hand_worked_example():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]]))
    assert fused == pytest.approx({"a": 1 / 61 + 1 / 62, "b": 1 / 62, "c": 1 / 63 + 1 / 61})
    assert list(fused) == ["a", "c", "b"]


@pytest.mark.parametrize(
    "scores, tokens, budget, kept, reason",
    [
        ([5.0], [10], 100, 1, "so few"),
        ([9, 8.5, 8, 1, 0.5], [10] * 5, 1000, 3, "drops sharply"),
        ([5, 4.8, 4.6, 4.4, 4.2, 4.0], [100] * 6, 350, 3, "budget"),
        ([20 - n for n in range(20)], [1] * 20, 1000, 12, "maximum"),
        ([1, 1, 1], [10] * 3, 1000, 3, "Kept all"),
    ],
)
def test_dynamic_top_k(scores, tokens, budget, kept, reason):
    count, why = choose_top_k(scores, tokens, budget)
    assert count == kept
    assert reason in why


@pytest.mark.parametrize("embedder", [None, WordEmbedder()])
def test_compression_only_removes_whole_sentences(embedder):
    text = "Refunds take five days. The sky is blue. Birds sing loudly. Ask support about a refund. Cars are fast."
    shorter = compress("how long does a refund take", text, embedder)
    assert "Refunds take five days." in shorter
    assert len(shorter) < len(text)
    assert all(part.strip() in text for part in shorter.split("[…]"))


def test_compression_keeps_everything_when_nothing_matches():
    text = "One fact here. Two facts here. Three facts here. Four facts here."
    assert compress("zebra", text, None) == text


def knowledge(embedder=None, **limits):
    options = {"max_bytes": 1_000_000, "max_chunks": 500, **limits}
    return KnowledgeBase(fake_models(embedder), **options)


def many(name, topic, paragraphs=30):
    return markdown(
        name, "\n\n".join(f"Paragraph {n} on {topic}. " + "word " * 40 for n in range(paragraphs))
    )


def test_removing_a_document_from_an_hnsw_index():
    base = knowledge(WordEmbedder())
    base.configure(ChunkingOptions(size=300, overlap=0), IndexKind.HNSW)
    cats, dogs = many("cats.md", "cats"), many("dogs.md", "dogs")
    base.add([cats, dogs])
    before = base.corpus
    base.remove(cats.id)
    assert {chunk.document_name for chunk in base.corpus.chunks} == {"dogs.md"}
    assert base.corpus.vectors.report.vectors == len(base.corpus.chunks)
    assert len(before.documents) == 2  # a run that already started keeps what it had


def test_unchanged_chunks_are_not_embedded_again():
    embedder = WordEmbedder()
    base = knowledge(embedder)
    base.add([many("a.md", "cats")])
    first = embedder.embedded
    base.configure(base.options, IndexKind.HNSW)
    assert embedder.embedded == first
    base.add([many("a.md", "cats")])  # the same file twice changes nothing
    assert len(base.corpus.documents) == 1


@pytest.mark.parametrize("limits", [{"max_bytes": 500}, {"max_chunks": 3}])
def test_a_refused_document_leaves_the_old_ones_in_place(limits):
    base = knowledge(**limits)
    base.add([markdown("small.md")])
    with pytest.raises(KnowledgeLimitError):
        base.add([many("big.md", "cats")])
    assert [document.name for document in base.corpus.documents] == ["small.md"]


def test_without_the_embedding_model_only_keywords_are_indexed():
    base = knowledge()
    base.add([markdown()])
    assert base.corpus.vectors is None
    assert "not downloaded" in base.corpus.report.note
    with pytest.raises(KnowledgeLimitError, match="Semantic"):
        base.configure(ChunkingOptions(strategy="semantic"), IndexKind.FLAT)


def test_local_models_are_reported_missing_and_never_fetched(tmp_path):
    models = LocalModels(tmp_path)
    assert len(models.missing) == 2
    assert models.embedder() is None and models.reranker() is None


def test_filters_by_document_type_and_page():
    base = knowledge()
    base.add([markdown("a.md", "# A\nx"), markdown("b.txt", "y")])
    first = base.corpus.documents[0].id
    assert base.corpus.allowed(SearchFilter()) is None
    assert base.corpus.allowed(SearchFilter(document_ids=(first,))).tolist() == [0]
    assert base.corpus.allowed(SearchFilter(media_types=("text",))).tolist() == [1]
    assert base.corpus.allowed(SearchFilter(page_from=1)).tolist() == []
