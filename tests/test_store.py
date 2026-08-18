"""Vector store: add, search, citations through retrieval, persistence."""
import numpy as np
import pytest

import config
from app.retrieve.store import VectorStore


def _norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@pytest.fixture
def populated(chunk):
    rng = np.random.default_rng(0)
    vecs = _norm(rng.standard_normal((5, config.EMBED_DIM)).astype("float32"))
    chunks = [chunk(f"chunk {i}", source=f"d{i}.pdf", page=i + 1, index=i)
              for i in range(5)]
    store = VectorStore()
    store.add(vecs, chunks)
    return store, vecs, chunks


def test_add_and_size(populated):
    store, _, _ = populated
    assert store.size == 5


def test_search_ranks_by_similarity(populated):
    store, vecs, _ = populated
    results = store.search(vecs[2], k=3)
    assert results[0][0].index == 2
    assert abs(results[0][1] - 1.0) < 1e-4
    assert len(results) == 3


def test_citation_survives_search(populated):
    store, vecs, _ = populated
    assert store.search(vecs[2], k=1)[0][0].citation() == "d2.pdf (p.3)"


def test_k_clamped_to_corpus(populated):
    store, vecs, _ = populated
    assert len(store.search(vecs[0], k=99)) == 5


def test_mismatch_raises(chunk):
    store = VectorStore()
    v = np.zeros((2, config.EMBED_DIM), "float32")
    with pytest.raises(ValueError):
        store.add(v, [chunk("only one")])


def test_empty_store():
    store = VectorStore()
    store.add(np.zeros((0, config.EMBED_DIM), "float32"), [])
    assert store.size == 0
    assert store.search(np.zeros(config.EMBED_DIM, "float32")) == []


def test_save_load_roundtrip(populated, tmp_path):
    store, vecs, _ = populated
    store.save(tmp_path)
    assert VectorStore.exists(tmp_path)
    loaded = VectorStore.load(tmp_path)
    assert loaded.size == 5
    r = loaded.search(vecs[2], k=1)
    assert r[0][0].index == 2 and r[0][0].citation() == "d2.pdf (p.3)"
