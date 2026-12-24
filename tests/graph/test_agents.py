"""The planner with a scripted model. No provider is called."""

import time
from itertools import count
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from src.config.settings import Settings
from src.events.models import ApprovalEvent, CritiqueEvent, MemoryEvent, PlanEvent, ToolCallEvent
from src.graphs.session import SessionContext
from src.rag.ingestion import parse_document
from src.schemas.agents import Decision, RunOptions

DOCUMENT = "# Refunds\n\nRefunds take five days.\n\n# Shipping\n\nWe ship worldwide."


class ScriptedModel(BaseChatModel):
    """Answers by what it is asked to fill in. `script` can replace any of the answers."""

    script: dict[str, Any] = {}
    offered: tuple[str, ...] = ()

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        names = [tool.name if hasattr(tool, "name") else getattr(tool, "__name__", "") for tool in tools]
        return self.model_copy(update={"offered": tuple(names)})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self._reply(messages))])

    def _reply(self, messages):
        defaults = {
            "PlanIdea": {
                "mode": "delegate",
                "tasks": [{"agent": "documents", "objective": "Find how long refunds take"}],
                "summary": "One search.",
            },
            "Review": {
                "verdict": "sufficient", "unsupported": [], "conflicts": [], "follow_ups": [], "summary": "Good."
            },
            "Candidates": {"memories": []},
        }  # fmt: skip
        for name, default in defaults.items():
            if name in self.offered:
                return self._call(
                    name, answer() if callable(answer := self.script.get(name, default)) else answer
                )
        if "search_documents" in self.offered:
            if messages[-1].type == "tool":
                return AIMessage("Refunds take five days [S1].")
            return self._call("search_documents", {"query": "how long refunds take"})
        if self.offered:  # a grading step or another helper
            raise RuntimeError("not scripted")
        return AIMessage("It takes five days [S1].")

    @staticmethod
    def _call(name, arguments):
        return AIMessage("", tool_calls=[{"name": name, "args": arguments, "id": f"call_{name}"}])


def ask(question="How long do refunds take?", **script):
    settings = Settings(deepseek_api_key="a-test-key-value")
    session = SessionContext.create(settings)
    session.runs._model_factory = lambda name, settings, **options: ScriptedModel(script=script)
    session.knowledge.add([parse_document("handbook.md", DOCUMENT.encode())])
    run = session.runs.start(
        question,
        conversation_id=session.conversation_id,
        model_name="deepseek:deepseek-flash",
        settings=settings,
        corpus=session.knowledge.corpus,
        options=RunOptions(mode="agents"),
    )
    return session, run


def events(session, run, kind):
    return [event for event in session.events.events(run.run_id) if isinstance(event, kind)]


def test_a_question_is_planned_researched_checked_and_answered():
    session, run = ask()
    session.runs.wait(30)
    assert run.status == "completed", run.error
    assert "five days" in run.text
    assert [source.id for source in run.sources] == ["S1"]
    assert events(session, run, PlanEvent)[-1].tasks[0].agent == "documents"
    assert events(session, run, CritiqueEvent)[-1].verdict == "sufficient"
    assert {event.tool_name for event in events(session, run, ToolCallEvent)} == {"search_documents"}


def test_a_greeting_skips_the_agents():
    session, run = ask("hello", PlanIdea={"mode": "direct", "tasks": [], "summary": "A greeting."})
    session.runs.wait(30)
    assert run.status == "completed", run.error
    assert events(session, run, CritiqueEvent) == []


def test_the_verifier_can_send_work_back_five_times():
    numbers = count()
    weak = lambda: {  # noqa: E731
        "verdict": "insufficient", "unsupported": ["the number"], "conflicts": [], "summary": "Weak.",
        "follow_ups": [{"agent": "documents", "objective": f"Check the refund time again {next(numbers)}"}],
    }  # fmt: skip
    session, run = ask(Review=weak)
    session.runs.wait(30)
    assert run.status == "completed", run.error
    done = [event for event in events(session, run, CritiqueEvent) if event.status == "completed"]
    assert len(done) == 6  # the first check and one after each loop back


def wait_for_approval(session, run):
    for _ in range(300):
        if run.approvals:
            return run.approvals[0]
        time.sleep(0.05)
    raise AssertionError(f"no approval was asked for ({run.status}, {run.error})")


INSTRUCTION = {"memories": [{"kind": "instruction", "text": "Answer in French.", "importance": 0.9}]}


def test_an_instruction_is_saved_only_after_a_yes():
    session, run = ask(Candidates=INSTRUCTION)
    approval = wait_for_approval(session, run)
    assert session.memory.records("procedural") == []
    session.runs.decide(approval.id, Decision(choice="approve"))
    session.runs.wait(30)
    assert run.status == "completed", run.error
    assert [record.text for record in session.memory.records("procedural")] == ["Answer in French."]
    asked = [event for event in events(session, run, ApprovalEvent) if event.status == "started"]
    assert len(asked) == 1  # the paused step runs twice, but reports itself once


def test_an_instruction_is_not_saved_after_a_no():
    session, run = ask(Candidates=INSTRUCTION)
    session.runs.decide(wait_for_approval(session, run).id, Decision(choice="reject"))
    session.runs.wait(30)
    assert run.status == "completed", run.error
    assert session.memory.records("procedural") == []
    assert "rejected" in {event.action for event in events(session, run, MemoryEvent)}


def test_stopping_while_an_approval_waits():
    session, run = ask(Candidates=INSTRUCTION)
    wait_for_approval(session, run)
    session.runs.cancel()
    session.runs.wait(10)
    assert run.status == "cancelled"
