"""Demo mode (deployment fallback).

The local embedding model (sentence-transformers + PyTorch) needs more
memory than free-tier hosts provide. In demo mode the app skips that
model entirely and loads a PREBUILT vector index over bundled sample
documents.

The honest constraint: retrieval needs the *question* embedded by the
same model that embedded the chunks — which we don't have at serve time.
So demo mode offers a fixed set of SAMPLE QUESTIONS whose query vectors
are ALSO precomputed and shipped. The visitor picks a question, we look
up its prebuilt vector, retrieve, and the LLM answers with citations —
all with zero ML dependencies on the host. Free-form typing is disabled
in demo mode (it would need the model); the repo/local run supports it.

Everything downstream of retrieval — grounding, citations, the answer —
is fully live.

Prebuilt artifacts are created by scripts/build_demo_index.py and
committed to data/index/.
"""

from __future__ import annotations

import json
import os

import numpy as np

import config

# Fixed demo questions — their vectors are precomputed by the build script.
SAMPLE_QUESTIONS = [
    "How many vacation days do employees get?",
    "What is the notice period for termination?",
    "How much does the Pro plan cost?",
    "How long are deleted files kept after deletion?",
    "How are files encrypted and secured?",
    "Can employees work remotely?",
]

_QUERY_VEC_FILE = "demo_query_vectors.json"


def demo_mode_enabled() -> bool:
    if os.environ.get("DOC_CHAT_DEMO"):
        return True
    try:
        import sentence_transformers  # noqa: F401
        return False
    except Exception:
        return True


def demo_index_available() -> bool:
    from app.retrieve.store import VectorStore
    return (VectorStore.exists(config.INDEX_DIR)
            and (config.INDEX_DIR / _QUERY_VEC_FILE).exists())


def load_demo_store():
    from app.retrieve.store import VectorStore
    return VectorStore.load(config.INDEX_DIR)


def load_demo_query_vectors() -> dict[str, np.ndarray]:
    """Map each sample question -> its precomputed query vector."""
    raw = json.loads((config.INDEX_DIR / _QUERY_VEC_FILE).read_text("utf-8"))
    return {q: np.array(v, dtype="float32") for q, v in raw.items()}


def save_demo_query_vectors(vectors: dict[str, list[float]]) -> None:
    (config.INDEX_DIR / _QUERY_VEC_FILE).write_text(
        json.dumps(vectors), encoding="utf-8")
