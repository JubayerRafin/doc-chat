"""Conversation & multi-turn retrieval (Milestone 5).

Two jobs:
1. Hold the running chat history (question/answer turns).
2. Make retrieval work for FOLLOW-UP questions.

The subtle problem: a follow-up like "what about the second one?" has no
standalone meaning — embedding it retrieves nothing useful. So before
retrieval we rewrite a follow-up into a self-contained query using the
recent history ("what about the second termination clause?"). That
rewrite is a cheap LLM call; if it fails or there's no history, we fall
back to the raw question.

The answer prompt also receives recent turns so the model can resolve
references naturally in its wording.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import config


@dataclass
class Turn:
    question: str
    answer: str


@dataclass
class Conversation:
    turns: list[Turn] = field(default_factory=list)

    def add(self, question: str, answer: str) -> None:
        self.turns.append(Turn(question=question, answer=answer))

    def recent(self, n: int = 3) -> list[Turn]:
        return self.turns[-n:]

    def clear(self) -> None:
        self.turns.clear()

    def is_empty(self) -> bool:
        return not self.turns


_REWRITE_SYSTEM = """You rewrite a follow-up question into a standalone \
question using the conversation history. Output ONLY the rewritten question, \
nothing else. If the question is already self-contained, output it unchanged. \
Keep it short and specific."""


def condense_question(question: str, conversation: Conversation) -> str:
    """Rewrite a follow-up into a standalone query using recent history.

    Falls back to the original question if there's no history, no API key,
    or the rewrite call fails — retrieval still works, just less precisely
    on pronouns/references.
    """
    if conversation.is_empty() or not os.environ.get("ANTHROPIC_API_KEY"):
        return question

    history = "\n".join(f"Q: {t.question}\nA: {t.answer[:200]}"
                        for t in conversation.recent(3))
    prompt = (f"Conversation so far:\n{history}\n\n"
              f"Follow-up question: {question}\n\n"
              "Rewrite as a standalone question:")
    try:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=100,
            system=_REWRITE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        rewritten = "".join(b.text for b in resp.content
                            if b.type == "text").strip()
        return rewritten or question
    except Exception:  # noqa: BLE001 - rewrite is best-effort
        return question
