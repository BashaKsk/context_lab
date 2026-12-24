from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from src.ui.components.chat import without_images

ROOT = Path(__file__).parents[2]
DETAIL_PAGES = sorted(path.name for path in (ROOT / "pages").glob("*.py") if path.name != "workspace.py")
SESSION = "contextlab_session"


@pytest.fixture(autouse=True)
def fast_demo_model(request, monkeypatch):
    """Skip the demo model's typing delay, except where the test needs a run in progress."""
    if "real_speed" not in request.keywords:
        monkeypatch.setattr("src.config.models.time", SimpleNamespace(sleep=lambda seconds: None))


@pytest.fixture
def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()


def finish_run(app):
    app.session_state[SESSION].runs.wait(20)
    return app.run()


def text(app):
    return " ".join(str(item.value) for item in [*app.markdown, *app.caption, *app.text, *app.warning])


def test_workspace_opens_empty(app):
    assert not app.exception
    assert "Ask something to see what the model receives" in text(app)


def test_a_question_fills_the_workspace(app):
    app.chat_input[0].set_value("hello there").run()
    finish_run(app)
    assert not app.exception
    assert "hello there" in text(app)
    assert "scripted reply" in text(app)
    assert "Last model call: answer" in text(app)
    assert len(app.chat_input) == 1


@pytest.mark.parametrize("page", DETAIL_PAGES)
def test_detail_pages_open_before_and_after_a_run(app, page):
    app.switch_page(f"pages/{page}").run()
    assert not app.exception
    app.switch_page("pages/workspace.py").run()
    app.chat_input[0].set_value("hello there").run()
    finish_run(app)
    app.switch_page(f"pages/{page}").run()
    assert not app.exception


@pytest.mark.real_speed
def test_a_run_survives_a_page_change(app):
    app.chat_input[0].set_value("hello there").run()
    app.switch_page("pages/timeline.py").run()
    assert app.session_state[SESSION].runs.active is not None
    finish_run(app)
    assert not app.exception
    [run] = app.session_state[SESSION].runs.runs(app.session_state[SESSION].conversation_id)
    assert run.status == "completed"


def test_choosing_a_model_without_a_key_names_the_variable(app):
    app.selectbox[0].select("deepseek:deepseek-flash").run()
    assert "DEEPSEEK_API_KEY" in app.warning[0].value
    app.chat_input[0].set_value("hello").run()
    assert "DEEPSEEK_API_KEY" in app.error[0].value
    assert not app.exception


def test_two_windows_are_separate(app):
    other = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    app.chat_input[0].set_value("only in the first window").run()
    finish_run(app)
    other.run()
    assert "only in the first window" not in text(other)
    assert app.session_state[SESSION].session_id != other.session_state[SESSION].session_id


def test_sample_documents_can_be_added_and_searched(app):
    app.button(key="sample_workspace").click().run()
    assert not app.exception
    assert len(app.session_state[SESSION].knowledge.corpus.documents) == 5
    app.chat_input[0].set_value("Why does removing a document rebuild the HNSW index?").run()
    finish_run(app)
    assert "passages sent were cited" in text(app)
    app.switch_page("pages/knowledge_base.py").run()
    assert not app.exception
    app.text_input[0].set_value("recursion limit")
    next(button for button in app.button if button.label == "Search").click().run()
    assert not app.exception
    assert "The passages" in text(app)


def test_models_are_offered_but_not_downloaded(app):
    app.switch_page("pages/knowledge_base.py").run()
    assert any(button.label == "Download 147 MB" for button in app.button)


def test_images_in_replies_are_not_loaded():
    assert (
        without_images("a ![x](https://example.com/?q=chat) b") == r"a \![x](https://example.com/?q=chat) b"
    )


def test_compact_at_changes_the_working_limit(app):
    next(box for box in app.selectbox if box.label == "Compact at").set_value(8_000).run()
    assert not app.exception
    assert app.session_state[SESSION].context.working_limit == 8_000
