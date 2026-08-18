"""Answer generation: grounding, degradation, citations (mocked API)."""
import os

import pytest

from app.generate import answerer


@pytest.fixture(autouse=True)
def clean_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield


def test_no_chunks_honest(chunk):
    a = answerer.generate_answer("q", [])
    assert a.ok and "couldn't find" in a.text.lower()


def test_no_key_degrades(chunk):
    a = answerer.generate_answer("q", [chunk("some text")])
    assert not a.ok and "API_KEY" in a.error


def test_context_numbers_passages(chunk):
    chunks = [chunk("Notice is 30 days.", "c.pdf", 3, 0),
              chunk("Cancel in writing.", "c.pdf", 4, 1)]
    ctx = answerer._build_context(chunks)
    assert "[1]" in ctx and "[2]" in ctx
    assert "c.pdf (p.3)" in ctx and "c.pdf (p.4)" in ctx


def test_successful_answer_mocked(chunk, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    chunks = [chunk("Notice is 30 days.", "c.pdf", 3, 0)]

    class Blk:
        type = "text"; text = "Terminate with 30 days notice [1]."
    class Resp:
        content = [Blk()]
    class Msgs:
        def create(self, **kw):
            assert "30 days" in kw["messages"][0]["content"]
            assert kw["system"]
            return Resp()
    class Client:
        messages = Msgs()
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: Client())

    a = answerer.generate_answer("How to terminate?", chunks)
    assert a.ok and "[1]" in a.text
    assert a.sources == chunks


def test_history_included(chunk, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    chunks = [chunk("Notice is 30 days.", "c.pdf", 3, 0)]

    class Blk:
        type = "text"; text = "Yes [1]."
    class Resp:
        content = [Blk()]
    class Msgs:
        def create(self, **kw):
            assert "Recent conversation:" in kw["messages"][0]["content"]
            return Resp()
    class Client:
        messages = Msgs()
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: Client())

    a = answerer.generate_answer("waived?", chunks, history="Q: notice? A: 30 days.")
    assert a.ok


def test_api_failure_degrades(chunk, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")

    class Msgs:
        def create(self, **kw): raise RuntimeError("down")
    class Client:
        messages = Msgs()
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: Client())

    a = answerer.generate_answer("q", [chunk("text")])
    assert not a.ok and "failed" in a.error.lower()
