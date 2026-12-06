from pathlib import Path
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from app import components
from src.answer.generate import Answer
from src.retrieve.context import Context, ContextItem
from src.service import AskResult

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


class FakeDB:
    def run(self, query, **params):
        return []

    run_read = run


class FakeService:
    def __init__(self, fail=False):
        self.db = FakeDB()
        self.settings = SimpleNamespace()
        self.fail = fail

    def ask(self, q):
        if self.fail:
            raise RuntimeError("ollama down")
        ctx = Context(
            items=[ContextItem(key="F1", text="APT29 uses T1190", kind="fact")],
            empty=False,
        )
        r = SimpleNamespace(
            context=ctx,
            route="LOCAL",
            trace=["a", "b"],
            subgraph_uids={"x"},
            technique_uids={"T1190"},
        )
        return AskResult(
            question=q,
            answer=Answer(text="APT29 uses T1190 [F1]", citations=["F1"]),
            retrieval=r,
            navigator={"name": "n", "techniques": []},
            llm_seconds=0.1,
            elapsed_ms=5,
        )


@pytest.fixture
def app(monkeypatch):
    def make(fail=False):
        st.cache_resource.clear()
        monkeypatch.setenv("TG_UI_FAKE", "1")
        monkeypatch.setattr(components, "build_service", lambda: FakeService(fail))
        monkeypatch.setattr(
            components, "EVAL_DIR", components.EVAL_DIR / "does-not-exist"
        )
        return AppTest.from_file(str(APP), default_timeout=30).run()

    return make


def test_app_runs_with_four_tabs(app):
    at = app()
    assert not at.exception
    assert [t.label for t in at.tabs] == [
        "Ask",
        "Actor dossier",
        "Exposure report",
        "Evaluation",
    ]
    assert any("No evaluation runs" in i.value for i in at.info)


def test_ask_renders_answer_and_download(app):
    at = app()
    at.text_input(key="ask_q").set_value("who uses T1190?").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("APT29 uses T1190" in m.value for m in at.markdown)
    assert at.get("download_button")


def test_ask_failure_shows_error_not_traceback(app):
    at = app(fail=True)
    at.text_input(key="ask_q").set_value("q").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("ollama down" in e.value for e in at.error)
