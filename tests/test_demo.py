"""Demo mode toggle and artifact detection."""
import numpy as np

import config
from app import demo


def test_demo_enabled_via_env(monkeypatch):
    monkeypatch.setenv("DOC_CHAT_DEMO", "1")
    assert demo.demo_mode_enabled() is True


def test_sample_questions_present():
    assert len(demo.SAMPLE_QUESTIONS) >= 4
    assert all(isinstance(q, str) and q for q in demo.SAMPLE_QUESTIONS)


def test_query_vector_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    vecs = {q: list(np.random.rand(config.EMBED_DIM))
            for q in demo.SAMPLE_QUESTIONS[:2]}
    demo.save_demo_query_vectors(vecs)
    loaded = demo.load_demo_query_vectors()
    assert set(loaded) == set(vecs)
    assert loaded[demo.SAMPLE_QUESTIONS[0]].shape == (config.EMBED_DIM,)
