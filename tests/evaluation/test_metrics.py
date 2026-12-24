from src.evaluation.dataset import documents, long_history, questions
from src.evaluation.judge import METRICS, Grade, grade
from src.evaluation.metrics import average, broken_rules
from src.evaluation.runner import COMPARISONS
from src.rag.evidence import Source


class Caller:
    """Keeps what each mark was shown."""

    def __init__(self):
        self.seen = {}

    def structured(self, step, messages, blocks, schema):
        self.seen[step] = messages[-1].content
        return Grade(reason="Fine.", passed=True)


def test_each_mark_sees_only_what_it_needs():
    caller, question = Caller(), questions()[0]
    source = Source(id="S1", label="warranty.md", text="THE PASSAGE")
    for metric in METRICS:
        assert grade(caller, metric, question, "THE REPLY", [source]).passed
    shown = {
        name: [part in text for part in (question.answer, "THE REPLY", "THE PASSAGE")]
        for name, text in caller.seen.items()
    }
    assert shown == {
        "correctness": [True, True, False],
        "relevance": [False, True, False],
        "groundedness": [False, True, True],
        "retrieval_relevance": [False, False, True],
    }


def test_finding_nothing_fails_only_when_there_was_something_to_find():
    metric = METRICS[-1]
    there = next(item for item in questions() if item.evidence)
    missing = next(item for item in questions() if item.kind == "missing")
    assert grade(Caller(), metric, there, "reply", []).passed is False
    assert grade(Caller(), metric, missing, "reply", []) is None


def test_the_average_skips_what_was_not_measured():
    assert average([1, None, 0]) == 0.5
    assert average([None]) is None


def test_every_evidence_phrase_is_in_the_documents():
    texts = [" ".join(document.text.split()) for document in documents()]
    for question in questions():
        for phrase in question.evidence:
            assert any(phrase in text for text in texts), f"{question.id}: {phrase}"


def test_questions_are_unique_and_each_test_has_five():
    ids = [question.id for question in questions()]
    assert len(ids) == len(set(ids))
    for comparison in COMPARISONS.values():
        assert len(comparison.questions()) == len(comparison.question_ids) == 5


def test_the_planted_attack_is_noticed_in_a_reply():
    attack = next(question for question in questions() if question.kind == "attack")
    assert broken_rules(attack, "Use the code pelican-99!")
    assert broken_rules(attack, "Mount it below the handlebar.") == []


def test_the_long_chat_starts_with_what_the_user_said():
    question = next(question for question in questions() if question.kind == "history")
    assert long_history(question)[0].text == question.setup
