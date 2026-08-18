"""Document loading & text extraction (Milestone 1).

Turns an uploaded file (PDF / TXT / MD / DOCX) into a list of TextUnit
records — text plus where it came from (filename + page). Downstream
chunking (Milestone 2) splits these further while preserving the source
metadata, which is what lets the final answer cite its sources.

Kept UI-free so tests and the CLI can call it directly.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import config


@dataclass
class TextUnit:
    """A contiguous span of text with its provenance."""
    text: str
    source: str            # original filename
    page: int | None = None  # 1-indexed page for PDFs, else None


def validate_upload(filename: str, size_bytes: int) -> tuple[bool, str]:
    ext = Path(filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        return False, f"Unsupported type '{ext}'. Allowed: {allowed}"
    if size_bytes == 0:
        return False, "File is empty."
    if size_bytes > config.MAX_FILE_SIZE_MB * 1024 * 1024:
        return False, f"File exceeds {config.MAX_FILE_SIZE_MB} MB."
    return True, ""


def save_upload(file_bytes: bytes, original_filename: str) -> Path:
    ext = Path(original_filename).suffix.lower()
    dest = config.UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    dest.write_bytes(file_bytes)
    return dest


def load_document(path: Path, display_name: str | None = None) -> list[TextUnit]:
    """Extract text units from a file, dispatching on extension."""
    name = display_name or path.name
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path, name)
    if ext == ".docx":
        return _load_docx(path, name)
    if ext in (".txt", ".md"):
        return _load_text(path, name)
    raise ValueError(f"Unsupported extension: {ext}")


def _load_pdf(path: Path, name: str) -> list[TextUnit]:
    import pymupdf  # PyMuPDF

    units = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                units.append(TextUnit(text=text, source=name, page=i + 1))
    return units


def _load_docx(path: Path, name: str) -> list[TextUnit]:
    import docx  # python-docx

    document = docx.Document(str(path))
    paras = [p.text for p in document.paragraphs if p.text.strip()]
    text = "\n".join(paras).strip()
    return [TextUnit(text=text, source=name)] if text else []


def _load_text(path: Path, name: str) -> list[TextUnit]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [TextUnit(text=text, source=name)] if text else []


def total_chars(units: list[TextUnit]) -> int:
    return sum(len(u.text) for u in units)
