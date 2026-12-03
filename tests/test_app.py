"""Smoke tests for the Streamlit app, using Streamlit's headless AppTest.

They use a fake embedding model and a fake language model, so there are no downloads,
no API keys and no network. Skipped automatically if streamlit is not installed.
"""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from conftest import fake_embed  # noqa: E402
from rag.generator import Generator  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"

DOC = (
    "Smart Attendance System. This project builds a face-recognition attendance tracker for "
    "colleges. It records who is present in class and stores daily reports for teachers.\n\n"
    "The system uses a camera at the classroom door and a database of student photos. "
    "Teachers can export monthly attendance as a spreadsheet."
)
TOC = "1.1 Purpose 1.2 Scope 1.3 Overview 1.4 Context 2.1 Functions 2.2 Systems 2.3 Users 2.4 Problem"


class FakeModel:
    def encode(self, texts, **kwargs):
        return fake_embed(texts)


class FakeLLM(Generator):
    """Pretends to be Claude. Records what it was given so tests can check it read everything."""

    seen: list = []

    @property
    def provider(self):
        return "anthropic"

    def _chat(self, system, messages, max_tokens, cache_prefix=None):
        FakeLLM.seen.append((messages[-1]["content"], cache_prefix or ""))
        return "BRIEF: a face-recognition attendance tracker."

    def _stream_chat(self, system, messages, max_tokens, cache_prefix=None):
        FakeLLM.seen.append((messages[-1]["content"], cache_prefix or ""))
        yield "It is a "
        yield "face-recognition attendance tracker."


@pytest.fixture
def app(tmp_path, monkeypatch):
    import streamlit as st

    import rag.vectorstore as vs

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(vs, "_load_model", lambda name: FakeModel())
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("QUERY_LOG", str(tmp_path / "q.jsonl"))
    st.cache_resource.clear()
    FakeLLM.seen = []

    seed = RAGPipeline(index_dir=str(tmp_path / "index" / "default"), embedder=fake_embed,
                       log_path="")
    seed.ingest("project.txt", (TOC + "\n\n" + DOC).encode())
    return tmp_path


def run_app():
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception, at.exception
    return at.chat_message[-1].markdown[0].value


def test_app_starts_with_an_existing_index(app):
    at = run_app()
    assert "Chat with your documents" in at.title[0].value
    assert not at.info or "Add a document" not in at.info[0].value


def test_free_mode_overview_is_honest_and_skips_the_contents_page(app):
    at = run_app()
    reply = ask(at, "what is this document about")
    assert "can't write a summary" in reply
    assert "face-recognition" in reply  # the real opening, not the table of contents
    assert "1.1 Purpose" not in reply


def test_free_mode_specific_question_still_quotes_sentences(app):
    at = run_app()
    reply = ask(at, "What does the camera at the classroom door do?")
    assert reply.startswith("Here is what your documents say")


def test_deep_read_sends_the_whole_document_to_the_model(app, monkeypatch):
    import rag.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "Generator", FakeLLM)
    at = run_app()
    reply = ask(at, "what is this document about?")
    assert "face-recognition attendance tracker" in reply
    question, context = FakeLLM.seen[-1]
    assert question == "what is this document about?"
    assert "Teachers can export monthly attendance" in context  # the LAST paragraph was sent too
    assert '<document source="project.txt">' in context
    assert "Sources (1)" in [e.label for e in at.expander]


def test_free_mode_banner_explains_it_cannot_summarise(app):
    at = run_app()
    assert any("cannot explain or summarise" in i.value for i in at.sidebar.info)


def test_deep_read_toggle_is_on_and_follow_up_keeps_history(app, monkeypatch):
    import rag.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "Generator", FakeLLM)
    at = run_app()
    deep = next(t for t in at.sidebar.toggle if t.label == "Read the whole document")
    assert deep.value is True
    ask(at, "what is this document about?")
    ask(at, "who exports the reports?")
    assert FakeLLM.seen[-1][0] == "who exports the reports?"
    assert len(at.chat_message) == 4  # two questions, two answers
