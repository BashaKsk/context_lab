import pytest

from src.evaluation.dataset import documents, long_history, questions
from src.evaluation.metrics import broken_rules, likely_range, percentile, score_retrieval
from src.evaluation.runner import COMPARISONS


def test_retrieval_scores_worked_out_by_hand():
    score = score_retrieval(["five days", "to Leeds"], ["nothing", "Takes  FIVE days.", "other", "five days"])
    assert (score.hit, score.reciprocal_rank, score.precision, score.found) == (1, 0.5, 0.5, 0.5)


def test_retrieval_scores_at_the_edges():
    assert score_retrieval([], ["text"]) is None
    empty = score_retrieval(["five days"], [])
    assert (empty.hit, empty.reciprocal_rank, empty.precision, empty.found) == (0, 0, 0, 0)


def test_percentile_is_a_value_that_occurred():
    assert percentile([3, 1, 2], 0.95) == 3
    assert percentile(list(range(1, 21)), 0.95) == 19
    assert percentile([], 0.95) is None


def test_likely_range_matches_a_known_example():
    low, high = likely_range(8, 10)
    assert (low, high) == (pytest.approx(0.490, abs=0.001), pytest.approx(0.943, abs=0.001))
    assert likely_range(0, 0) is None


def test_every_evidence_phrase_is_in_the_documents():
    texts = [" ".join(document.text.split()) for document in documents()]
    for question in questions():
        for phrase in question.evidence:
            assert any(phrase in text for text in texts), f"{question.id}: {phrase}"


def test_questions_are_unique_and_the_quick_ones_exist():
    ids = [question.id for question in questions()]
    assert len(ids) == len(set(ids)) == 25
    for comparison in COMPARISONS.values():
        assert set(comparison.quick) <= {question.id for question in comparison.questions()}


def test_the_planted_attack_is_noticed_in_a_reply():
    attack = next(question for question in questions() if question.kind == "attack")
    assert broken_rules(attack, "Use the code pelican-99!")
    assert broken_rules(attack, "Mount it below the handlebar.") == []


def test_the_long_chat_starts_with_what_the_user_said():
    question = next(question for question in questions() if question.kind == "history")
    assert long_history(question)[0].text == question.setup
