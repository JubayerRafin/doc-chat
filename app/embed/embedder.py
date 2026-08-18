"""Embeddings (Milestone 3).

Turns text into vectors using a local sentence-transformers model —
no API key, and (the selling point) document content never leaves the
machine for retrieval. Only the final question + retrieved snippets go
to the LLM in Milestone 4.

The model is heavy (pulls in PyTorch), so:
- it's imported lazily, inside the loader, not at module import; and
- the deployed app runs in demo mode with PRECOMPUTED vectors, never
  importing this at all (see app/demo handling in later milestones).

Kept backend-agnostic: embed_texts() returns a plain numpy array, so
the vector store and retriever never touch sentence-transformers.
"""

from __future__ import annotations

import numpy as np

import config

_model = None


def _get_model():
    """Lazy singleton — the ~90 MB model loads once, on first embed."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of texts → (n, EMBED_DIM) float32 array, L2-normalized.

    Normalizing means a dot product equals cosine similarity, which is
    what the FAISS inner-product index uses for ranking.
    """
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype="float32")
    model = _get_model()
    vecs = model.encode(texts, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)
    return vecs.astype("float32")


def embed_query(text: str) -> np.ndarray:
    """Embed a single query → (EMBED_DIM,) float32 vector."""
    return embed_texts([text])[0]
