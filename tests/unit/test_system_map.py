from itertools import combinations
from pathlib import Path
from typing import get_args

from src.events.models import EventBase, PatternName
from src.ui.visualizations import system_map as sm

ROOT = Path(__file__).parents[2]


def base(**fields):
    return {
        "run_id": "r", "session_id": "s", "agent_name": "a", "span_id": "sp", "dedupe_key": "k",
        "step": "answer", **fields,
    }  # fmt: skip


def test_every_pattern_and_step_has_a_box():
    ids = {placed.box.id for placed in sm.BOXES}
    assert len(ids) == len(sm.BOXES)
    assert set(sm.PATTERN_BOX) == set(PatternName)
    assert {*sm.PATTERN_BOX.values(), *sm.STEP_BOX.values()} <= ids


def test_boxes_do_not_overlap_and_stay_inside_the_map():
    for a in sm.BOXES:
        assert a.x >= 0 and a.x + a.width <= 1000
        assert a.y - a.height / 2 >= 0 and a.y + a.height / 2 <= sm.HEIGHT
    for a, b in combinations(sm.BOXES, 2):
        apart_x = a.x + a.width <= b.x or b.x + b.width <= a.x
        apart_y = abs(a.y - b.y) >= (a.height + b.height) / 2
        assert apart_x or apart_y, f"{a.box.id} overlaps {b.box.id}"


def test_every_box_opens_a_page_that_exists():
    assert all((ROOT / placed.page).is_file() for placed in sm.BOXES)
    assert sm.page_for("not-a-box") is None


def test_nothing_lights_up_without_events():
    states = sm.map_states([])
    assert {state.state for state in states.values()} == {"ready", "later"}
    assert states["rerank"] == sm.BoxState("later", "Phase 2")


def test_styles_cover_every_state():
    css = (ROOT / "src/ui/components/system_map.css").read_text()
    for state in get_args(sm.State):
        # "ready" is the plain look of .box itself.
        assert state == "ready" or f".{state} " in css
    assert set(get_args(EventBase.model_fields["status"].annotation)) <= set(get_args(sm.State))
