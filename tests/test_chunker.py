"""Chunking: boundaries, overlap, metadata, and the bugs we fixed."""
from app.ingest.chunker import chunk_units


def test_short_text_single_chunk(unit):
    chunks = chunk_units([unit("A short sentence.")])
    assert len(chunks) == 1 and chunks[0].index == 0


def test_metadata_and_citation(unit):
    chunks = chunk_units([unit("Some content.", source="doc.pdf", page=3)])
    assert chunks[0].page == 3
    assert chunks[0].citation() == "doc.pdf (p.3)"


def test_long_text_respects_size(unit):
    text = " ".join(f"This is sentence number {i} with words." for i in range(60))
    chunks = chunk_units([unit(text)], size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c.text) <= 240 for c in chunks)


def test_overlap_shares_content(unit):
    text = " ".join(f"Word{i}" for i in range(200))
    chunks = chunk_units([unit(text)], size=150, overlap=50)
    if len(chunks) > 1:
        tail_words = chunks[0].text[-30:].split()[:3]
        assert any(w in chunks[1].text for w in tail_words)


def test_overlap_zero_is_respected(unit):
    """Regression: `overlap or default` wrongly overrode a valid overlap=0."""
    huge = ("word " * 500).strip()
    chunks = chunk_units([unit(huge)], size=300, overlap=0)
    assert all(len(c.text) <= 300 for c in chunks)


def test_global_index_continuous(unit):
    units = [unit("Doc one page one.", "1.pdf", 1),
             unit("Doc one page two.", "1.pdf", 2),
             unit("Doc two content.", "2.txt", None)]
    chunks = chunk_units(units)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_empty_inputs(unit):
    assert chunk_units([unit("   ")]) == []
    assert chunk_units([]) == []


def test_paragraphs_preserved(unit):
    text = "First para about cats.\n\nSecond about dogs.\n\nThird about birds."
    chunks = chunk_units([unit(text)], size=40, overlap=0)
    joined = " ".join(c.text for c in chunks)
    assert all(w in joined for w in ("cats", "dogs", "birds"))
