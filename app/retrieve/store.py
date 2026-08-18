"""Vector store (Milestone 3).

Wraps a FAISS inner-product index plus the parallel list of Chunks, so a
query vector returns the actual source Chunks (with their citations), not
just row numbers. Handles building, saving, loading, and top-k search.

Vectors are L2-normalized upstream, so inner product == cosine
similarity; higher score = more relevant.

Persistence lets the app embed once and reuse — and lets us ship a
prebuilt index for demo mode (no embedding model needed at serve time).
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np

import config
from app.ingest.chunker import Chunk


class VectorStore:
    def __init__(self, dim: int | None = None):
        import faiss
        self.dim = dim or config.EMBED_DIM
        self.index = faiss.IndexFlatIP(self.dim)  # inner product = cosine here
        self.chunks: list[Chunk] = []

    def add(self, vectors: np.ndarray, chunks: list[Chunk]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError(f"{len(vectors)} vectors vs {len(chunks)} chunks")
        if len(vectors) == 0:
            return
        self.index.add(vectors.astype("float32"))
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, k: int | None = None
               ) -> list[tuple[Chunk, float]]:
        """Return up to k (chunk, similarity) pairs, most similar first."""
        k = k if k is not None else config.TOP_K
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        q = query_vec.reshape(1, -1).astype("float32")
        scores, ids = self.index.search(q, k)
        out = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            out.append((self.chunks[idx], float(score)))
        return out

    @property
    def size(self) -> int:
        return self.index.ntotal

    # --- persistence --------------------------------------------------------

    def save(self, dir_path: Path | None = None) -> Path:
        import faiss
        dir_path = dir_path or config.INDEX_DIR
        dir_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(dir_path / "vectors.faiss"))
        with (dir_path / "chunks.pkl").open("wb") as f:
            pickle.dump([asdict(c) for c in self.chunks], f)
        (dir_path / "meta.json").write_text(
            json.dumps({"dim": self.dim, "count": len(self.chunks)}),
            encoding="utf-8")
        return dir_path

    @classmethod
    def load(cls, dir_path: Path | None = None) -> "VectorStore":
        import faiss
        dir_path = dir_path or config.INDEX_DIR
        meta = json.loads((dir_path / "meta.json").read_text(encoding="utf-8"))
        store = cls(dim=meta["dim"])
        store.index = faiss.read_index(str(dir_path / "vectors.faiss"))
        with (dir_path / "chunks.pkl").open("rb") as f:
            store.chunks = [Chunk(**d) for d in pickle.load(f)]
        return store

    @staticmethod
    def exists(dir_path: Path | None = None) -> bool:
        dir_path = dir_path or config.INDEX_DIR
        return (dir_path / "vectors.faiss").exists() and \
               (dir_path / "chunks.pkl").exists()
