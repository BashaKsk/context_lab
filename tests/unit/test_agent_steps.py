from datetime import UTC, datetime

from src.events.emitter import EventEmitter
from src.events.models import PlanEvent, PlannedTask, ToolCallEvent
from src.ui.visualizations.agent_steps import steps, steps_html, working_html


def recorded():
    events = []
    emitter = EventEmitter(events.append, run_id="r", session_id="s", agent_name="planner")
    task = PlannedTask(id="t1", agent="documents", objective="Find <b>refunds</b>")
    emitter.point(PlanEvent, "plan", status="completed", tasks=(task,), explanation="One search.")
    emitter.point(
        ToolCallEvent,
        "search_documents",
        status="started",
        tool_name="search_documents",
        arguments='{"query": "refunds"}',
    )
    return events


def test_steps_name_the_work_and_what_still_runs():
    plan, search = steps(recorded())
    assert (plan.tag, plan.title, plan.running) == ("plan", "Planned 1 task", False)
    assert (search.tag, search.title, search.running) == ("tools", "Searching your files: refunds", True)
    assert "Searching your files: refunds" in working_html(recorded(), 1.0)


def test_step_text_cannot_add_markup():
    html = steps_html(recorded(), datetime.now(UTC), 1.0, is_open=True)
    assert "<b>refunds</b>" not in html
    assert steps_html([], datetime.now(UTC), 0, is_open=True) == ""
