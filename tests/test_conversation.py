"""Conversation history + follow-up condensation (mocked API)."""
import pytest

from app.generate.conversation import Conversation, condense_question


@pytest.fixture(autouse=True)
def clean_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    yield


def test_container_basics():
    conv = Conversation()
    assert conv.is_empty()
    conv.add("q1", "a1"); conv.add("q2", "a2")
    assert len(conv.turns) == 2 and not conv.is_empty()
    assert conv.recent(1)[0].question == "q2"
    conv.clear(); assert conv.is_empty()


def test_condense_no_history_passthrough():
    assert condense_question("What about X?", Conversation()) == "What about X?"


def test_condense_no_key_passthrough():
    conv = Conversation(); conv.add("notice period?", "30 days")
    assert condense_question("can it be waived?", conv) == "can it be waived?"


def test_condense_rewrites_mocked(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    conv = Conversation(); conv.add("notice period?", "30 days")

    class Blk:
        type = "text"; text = "Can the 30-day notice be waived?"
    class Resp:
        content = [Blk()]
    class Msgs:
        def create(self, **kw):
            assert "notice period" in kw["messages"][0]["content"]
            return Resp()
    class Client:
        messages = Msgs()
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: Client())

    assert condense_question("can it be waived?", conv) == \
        "Can the 30-day notice be waived?"


def test_condense_failure_falls_back(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    conv = Conversation(); conv.add("q", "a")

    class Msgs:
        def create(self, **kw): raise RuntimeError("down")
    class Client:
        messages = Msgs()
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: Client())

    assert condense_question("follow up?", conv) == "follow up?"
