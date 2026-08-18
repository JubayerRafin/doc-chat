"""Shared fixtures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.ingest.loader import TextUnit
from app.ingest.chunker import Chunk


@pytest.fixture
def unit():
    def make(text, source="doc.txt", page=None):
        return TextUnit(text=text, source=source, page=page)
    return make


@pytest.fixture
def chunk():
    def make(text, source="doc.pdf", page=1, index=0):
        return Chunk(text=text, source=source, page=page, index=index)
    return make
