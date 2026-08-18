"""Answer generation (Milestone 4).

Takes the chunks retrieved for a question, sends them to Claude with a
strict grounding prompt, and returns an answer that CITES its sources
and refuses to invent facts not present in the passages.

The anti-hallucination design is the whole point:
- passages are numbered [1], [2]… and the model must cite those numbers
- the prompt forbids using outside knowledge
- if the passages don't contain the answer, the model must say so

Requires ANTHROPIC_API_KEY in the environment. Never hardcode it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import config
from app.ingest.chunker import Chunk

SYSTEM_PROMPT = """You answer questions using ONLY the provided passages from \
the user's documents. Rules:
- Use only information in the passages. Do not use outside knowledge.
- Cite the passage number(s) you used, like [1] or [2][3], after each claim.
- If the passages do not contain the answer, say: "I couldn't find that in \
the provided documents." Do not guess.
- Be concise and direct."""


@dataclass
class Answer:
    text: str
    sources: list[Chunk]        # the chunks actually shown to the model
    ok: bool = True
    error: str = ""


def _build_context(chunks: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, 1):
        blocks.append(f"[{i}] (from {c.citation()})\n{c.text}")
    return "\n\n".join(blocks)


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def generate_answer(question: str, chunks: list[Chunk],
                    history: str = "") -> Answer:
    """Ask Claude to answer from the retrieved chunks. Never raises.

    `history` is optional recent conversation text, so the model can
    resolve references (e.g. "the second one") in its phrasing. Retrieval
    grounding is unchanged: the answer must still come from the chunks.
    """
    if not chunks:
        return Answer("I couldn't find anything relevant in the documents.",
                      [], ok=True)
    if not llm_available():
        return Answer("", chunks, ok=False,
                      error="ANTHROPIC_API_KEY not set — set it to enable answers.")

    context = _build_context(chunks)
    history_block = f"Recent conversation:\n{history}\n\n" if history else ""
    user_msg = (f"{history_block}Passages from the documents:\n\n{context}\n\n"
                f"Question: {question}\n\n"
                "Answer using only these passages, citing passage numbers.")

    try:
        import anthropic
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        resp = client.messages.create(
            model=config.LLM_MODEL,
            max_tokens=config.MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return Answer(text or "(empty response)", chunks, ok=True)
    except Exception as exc:  # noqa: BLE001 - surface any API failure gracefully
        return Answer("", chunks, ok=False, error=f"Answer generation failed: {exc}")
