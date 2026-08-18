"""Chunking (Milestone 2).

Splits TextUnits (from ingest/loader.py) into Chunks small enough to
embed and retrieve precisely, while preserving:
- source + page metadata (so answers can cite them), and
- enough surrounding context that a retrieved chunk still makes sense.

Design: paragraph-aware, sentence-fallback splitting with character
overlap. We split on the strongest available boundary first:
    paragraph break -> sentence end -> hard character cut
so we rarely slice through the middle of a sentence. Adjacent chunks
share CHUNK_OVERLAP characters, so a fact near a boundary appears in
both and can't fall through the crack between chunks.

Pure functions, no I/O — fully unit-testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import config
from app.ingest.loader import TextUnit


@dataclass
class Chunk:
    text: str
    source: str
    page: int | None
    index: int          # position within the whole corpus (assigned at end)

    def citation(self) -> str:
        return f"{self.source}" + (f" (p.{self.page})" if self.page else "")


_PARA_RE = re.compile(r"\n\s*\n")           # blank-line paragraph breaks
_SENT_RE = re.compile(r"(?<=[.!?])\s+")     # sentence boundaries


def _split_keep(text: str, size: int, overlap: int) -> list[str]:
    """Greedy pack units into <=size windows, splitting on the best boundary.

    Tries paragraphs, then sentences, then a hard cut for any single piece
    still longer than `size`. Overlap is applied between the resulting
    windows afterwards.
    """
    # first, break into atomic pieces on paragraph then sentence boundaries
    pieces: list[str] = []
    for para in _PARA_RE.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            pieces.append(para)
        else:
            for sent in _SENT_RE.split(para):
                sent = sent.strip()
                if not sent:
                    continue
                if len(sent) <= size:
                    pieces.append(sent)
                else:
                    # hard-cut an over-long sentence
                    for i in range(0, len(sent), size):
                        pieces.append(sent[i:i + size])

    # greedily pack pieces into windows up to `size`
    windows: list[str] = []
    cur = ""
    for piece in pieces:
        if not cur:
            cur = piece
        elif len(cur) + 1 + len(piece) <= size:
            cur += " " + piece
        else:
            windows.append(cur)
            cur = piece
    if cur:
        windows.append(cur)

    # apply character overlap: prepend the tail of the previous window
    if overlap > 0 and len(windows) > 1:
        overlapped = [windows[0]]
        for i in range(1, len(windows)):
            tail = windows[i - 1][-overlap:]
            overlapped.append((tail + " " + windows[i]).strip())
        windows = overlapped

    # final guard: force-split anything still over (size + overlap), which
    # only happens for pathological input with no natural boundaries
    cap = size + overlap
    normalized: list[str] = []
    for w in windows:
        if len(w) <= cap:
            normalized.append(w)
        else:
            for i in range(0, len(w), cap):
                normalized.append(w[i:i + cap])
    return normalized


def chunk_units(units: list[TextUnit],
                size: int | None = None,
                overlap: int | None = None) -> list[Chunk]:
    """Turn TextUnits into a flat, globally-indexed list of Chunks."""
    size = size if size is not None else config.CHUNK_SIZE
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP
    overlap = min(overlap, size // 2)  # guard: overlap can't swamp the window

    chunks: list[Chunk] = []
    for unit in units:
        for window in _split_keep(unit.text, size, overlap):
            if window.strip():
                chunks.append(Chunk(text=window, source=unit.source,
                                    page=unit.page, index=-1))
    for i, c in enumerate(chunks):
        c.index = i
    return chunks
