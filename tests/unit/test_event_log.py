import threading

import pytest

from src.events.emitter import EventEmitter
from src.events.log import EventLog
from src.events.models import AgentEvent, event_adapter
from src.events.redaction import Redactor
from src.events.snapshots import SnapshotStore
from src.schemas.context import PREVIEW_LENGTH, ContextBlock, ContextCategory, TokenCount


def emitter(log, run_id="run_1", agent="assistant"):
    return EventEmitter(log.append, run_id=run_id, session_id="ses_1", agent_name=agent)


def test_span_records_start_and_one_end_with_a_measured_duration():
    log = EventLog(Redactor())
    with emitter(log).agent_step("prepare", "Did a thing"):
        pass
    start, end = log.events()
    assert (start.status, end.status) == ("started", "completed")
    assert start.span_id == end.span_id
    assert start.duration_ms is None
    assert end.duration_ms >= 0


def test_span_is_marked_failed_when_the_work_raises():
    log = EventLog(Redactor())
    with pytest.raises(ValueError), emitter(log).agent_step("prepare", "Did a thing"):
        raise ValueError
    assert log.events()[-1].status == "failed"


def test_span_cannot_end_twice():
    log = EventLog(Redactor())
    with emitter(log).agent_step("prepare", "x") as span:
        span.finish()
        with pytest.raises(RuntimeError):
            span.finish()


def test_events_survive_a_json_round_trip():
    log = EventLog(Redactor())
    with emitter(log).agent_step("prepare", "x"):
        pass
    for event in log.events():
        assert event_adapter.validate_json(event_adapter.dump_json(event)) == event


def test_sequence_has_no_gaps_or_repeats_with_many_threads():
    log = EventLog(Redactor())

    def work(name):
        for step in range(50):
            with emitter(log, agent=name).agent_step(f"s{step}", "x"):
                pass

    threads = [threading.Thread(target=work, args=(f"agent_{n}",)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [event.seq for event in log.events()] == list(range(1, 801))


def test_repeated_step_is_kept_but_marked_as_replayed():
    log = EventLog(Redactor())
    for _ in range(2):
        with emitter(log).agent_step("prepare", "x"):
            pass
    assert len(log.events()) == 2
    assert len(log.events(include_replayed=True)) == 4


def test_oldest_run_is_dropped_whole_but_never_the_current_one():
    log = EventLog(Redactor(), max_events=5)
    for run_id, steps in [("old", 2), ("new", 4)]:
        for step in range(steps):
            with emitter(log, run_id=run_id).agent_step(f"s{step}", "x"):
                pass
    assert {event.run_id for event in log.events()} == {"new"}
    assert len(log.events()) == 8
    assert log.evicted == 4


def test_log_redacts_text():
    log = EventLog(Redactor(["planted-secret-value"]))
    log.append(
        AgentEvent(
            run_id="r", session_id="s", agent_name="a", step="x", span_id="sp", status="completed",
            dedupe_key="k", explanation="saw planted-secret-value",
        )
    )  # fmt: skip
    assert "planted-secret-value" not in log.events()[0].model_dump_json()


def block(content):
    return ContextBlock(
        block_id="b", category=ContextCategory.USER, label="q", content=content,
        tokens=TokenCount(value=1), trust="user",
    )  # fmt: skip


def test_snapshot_is_redacted_and_events_only_carry_a_preview():
    store = SnapshotStore(Redactor(["planted-secret-value"]))
    view = store.capture([block("planted-secret-value " * 100)])
    assert "planted-secret-value" not in store.get(view.snapshot_id)[0].content
    assert len(view.blocks[0].preview) <= PREVIEW_LENGTH


def test_old_snapshots_are_dropped():
    store = SnapshotStore(Redactor(), max_snapshots=2)
    views = [store.capture([block(str(n))]) for n in range(3)]
    assert store.get(views[0].snapshot_id) is None
    assert store.get(views[2].snapshot_id) is not None
