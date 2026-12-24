import json

import pytest
from langchain_core.messages import HumanMessage

from src.config.models import DemoChatModel, ModelConfigError
from src.config.settings import Settings
from src.events.models import ModelCallEvent
from src.graphs.runner import RunInProgress
from src.graphs.session import SessionContext
from src.rag.evidence import check_citations
from src.rag.ingestion import parse_document
from src.schemas.agents import RunOptions
from src.ui.visualizations.system_map import map_states

MODEL = "demo:offline"


def session_with(settings, model=None):
    session = SessionContext.create(settings)
    session.runs._model_factory = lambda name, settings, **options: model or DemoChatModel(delay_s=0)
    return session


PLAIN = RunOptions(memory=False)


def ask(session, settings, question="hello", model_name=MODEL):
    run = session.runs.start(
        question,
        conversation_id=session.conversation_id,
        model_name=model_name,
        settings=settings,
        options=PLAIN,
    )
    session.runs.wait(20)
    return run


def model_call(session, run):
    return [event for event in session.events.events(run.run_id) if isinstance(event, ModelCallEvent)][-1]


def test_run_streams_a_reply_and_records_every_step(settings):
    session = session_with(settings)
    run = ask(session, settings)
    assert run.status == "completed"
    assert "scripted reply" in run.text
    hidden = ("checkpoint", "context_operation", "budget")
    steps = [(e.kind, e.step, e.status) for e in session.events.events(run.run_id) if e.kind not in hidden]
    assert steps == [
        ("run", "run", "started"),
        ("agent", "prepare", "started"),
        ("agent", "prepare", "completed"),
        ("agent", "load_memory", "skipped"),
        ("routing", "after_load_memory", "completed"),
        ("model_call", "answer", "started"),
        ("model_call", "answer", "completed"),
        ("agent", "save_memory", "skipped"),
        ("run", "run", "completed"),
    ]


def test_map_lights_up_only_what_ran(settings):
    session = session_with(settings)
    states = map_states(session.events.events(ask(session, settings).run_id))
    done = {box for box, state in states.items() if state.state == "completed"}
    assert done == {
        "question", "assemble", "final_context", "model", "direct_answer", "short_term", "answer",
        "budget",
    }  # fmt: skip


def test_demo_counts_stay_estimates(settings):
    session = session_with(settings)
    call = model_call(session, ask(session, settings))
    assert call.is_demo_model and call.usage is None
    assert call.input_tokens.is_estimate and call.output_tokens.is_estimate


def test_provider_usage_replaces_the_estimate(settings):
    session = session_with(settings, UsageModel())
    call = model_call(session, ask(session, settings))
    assert (call.input_tokens.value, call.input_tokens.method) == (777, "provider_usage")
    assert sum(item.tokens.value for item in call.input_split) == 777


class UsageModel(DemoChatModel):
    delay_s: float = 0

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        *_, last = super()._stream(messages, stop, run_manager, **kwargs)
        last.message.usage_metadata = {"input_tokens": 777, "output_tokens": 5, "total_tokens": 782}
        yield last


def test_history_is_remembered_within_a_chat_and_not_across_chats(settings):
    session = session_with(settings)
    ask(session, settings, "first")
    second = model_call(session, ask(session, settings, "second"))
    assert [ref.label for ref in second.context.blocks] == [
        "System instructions", "Earlier question", "Earlier reply", "Current question",
    ]  # fmt: skip
    assert len(session.runs.saved_messages(session.conversation_id)) == 4
    session.new_conversation()
    assert len(model_call(session, ask(session, settings, "third")).context.blocks) == 2


def test_cancel_stops_early_and_the_next_run_works(settings):
    session = session_with(settings, DemoChatModel(delay_s=0.05))
    run = session.runs.start(
        "hello", conversation_id=session.conversation_id, model_name=MODEL, settings=settings
    )
    with pytest.raises(RunInProgress):
        ask(session, settings)
    session.runs.cancel()
    session.runs.wait(5)
    assert run.status == "cancelled"
    assert session.events.events(run.run_id)[-1].status == "cancelled"
    assert session.runs.active is None
    assert ask(session, settings).status == "completed"


def test_failure_is_explained_without_provider_text(settings, caplog):
    class Rejected(Exception):
        status_code = 401

    class BrokenModel(DemoChatModel):
        def _stream(self, *args, **kwargs):
            raise Rejected("invalid key planted-secret-value")
            yield

    session = session_with(settings, BrokenModel())
    run = ask(session, settings)
    assert run.status == "failed"
    assert "rejected the API key" in run.error
    everything = json.dumps([event.model_dump(mode="json") for event in session.events.events()])
    assert "planted-secret-value" not in everything + run.error + caplog.text
    assert map_states(session.events.events(run.run_id))["model"].state == "failed"


def test_missing_key_stops_before_a_run_starts(settings):
    session = SessionContext.create(settings)
    with pytest.raises(ModelConfigError, match="DEEPSEEK_API_KEY"):
        ask(session, settings, model_name="deepseek:deepseek-flash")
    assert session.runs.runs(session.conversation_id) == []


def test_planted_secret_is_in_no_event_or_snapshot(monkeypatch):
    secret = "planted-secret-value"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    settings = Settings()
    session = session_with(settings)
    run = ask(session, settings, f"my key is {secret}")
    ask(session, settings, "again")
    events = json.dumps([event.model_dump(mode="json") for event in session.events.events()])
    blocks = [
        block.model_dump_json()
        for event in session.events.events()
        if isinstance(event, ModelCallEvent)
        for block in session.snapshots.get(event.context.snapshot_id)
    ]
    assert secret not in events + "".join(blocks)
    assert secret in run.text  # the model itself still received the original question


def test_sessions_share_nothing(settings):
    first, second = session_with(settings), session_with(settings)
    second.conversation_id = first.conversation_id
    run = ask(first, settings, "only in the first")
    assert second.events.events() == []
    assert second.runs.runs(first.conversation_id) == []
    assert second.runs.saved_messages(first.conversation_id) == []
    assert second.snapshots.get(model_call(first, run).context.snapshot_id) is None


DOCUMENT = "# Refunds\n\nRefunds take five days.\n\n# Shipping\n\nWe ship worldwide."


def ask_documents(session, settings, question, **options):
    session.knowledge.add([parse_document("handbook.md", DOCUMENT.encode())])
    run = session.runs.start(
        question,
        conversation_id=session.conversation_id,
        model_name=MODEL,
        settings=settings,
        corpus=session.knowledge.corpus,
        options=RunOptions(mode="search", search=options.get("search", session.search), memory=False),
    )
    session.runs.wait(20)
    return run


def test_documents_are_searched_and_cited(settings):
    session = session_with(settings)
    run = ask_documents(session, settings, "how long do refunds take")
    assert run.status == "completed"
    assert check_citations(run.text, {source.id for source in run.sources}) == (["S1"], [])
    assert "five days" in run.sources[0].found.text
    blocks = model_call(session, run).context.blocks
    assert {block.trust for block in blocks if block.category == "retrieved_documents"} == {"untrusted"}
    states = map_states(session.events.events(run.run_id))
    assert states["bm25"].state == "completed"
    assert states["dense"].state == "skipped" and "not downloaded" in states["dense"].detail
    assert states["vector_index"].state == "ready"


def test_old_sources_are_not_sent_again(settings):
    session = session_with(settings)
    ask_documents(session, settings, "refunds")
    follow_up = ask_documents(session, settings, "hello again", search=None)
    assert follow_up.sources == ()
    text = " ".join(block.label for block in model_call(session, follow_up).context.blocks)
    assert "S1" not in text
    assert "<source" not in " ".join(m.text for m in session.runs.saved_messages(session.conversation_id))


def test_finding_nothing_is_said_to_the_model(settings):
    session = session_with(settings)
    run = ask_documents(session, settings, "zebra")
    system = session.snapshots.get(model_call(session, run).context.snapshot_id)[0]
    assert run.sources == ()
    assert "found nothing" in system.content


def test_helper_replies_never_appear_in_the_chat(settings, monkeypatch):
    def leaky(self, question, history=()):
        list(DemoChatModel(delay_s=0).stream([HumanMessage("helper call")]))
        return []

    monkeypatch.setattr("src.graphs.chat.RetrievalPipeline.run", leaky)
    session = session_with(settings)
    run = ask_documents(session, settings, "refunds")
    assert run.text.count("scripted reply") == 1
    assert "helper call" not in run.text
