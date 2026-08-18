"""Document loading across formats + upload validation."""
import pymupdf
import pytest

from app.ingest import loader


def test_validation():
    assert loader.validate_upload("a.pdf", 1000)[0]
    assert not loader.validate_upload("a.exe", 1000)[0]
    assert not loader.validate_upload("a.pdf", 0)[0]
    assert not loader.validate_upload("a.pdf", 999 * 1024 * 1024)[0]


def test_pdf_pages_and_metadata(tmp_path):
    d = pymupdf.open()
    d.new_page().insert_text((72, 72), "First page about cats.")
    d.new_page().insert_text((72, 72), "Second page about dogs.")
    p = tmp_path / "a.pdf"; d.save(p); d.close()
    units = loader.load_document(p, "a.pdf")
    assert len(units) == 2
    assert units[0].page == 1 and units[1].page == 2
    assert "cats" in units[0].text
    assert units[0].source == "a.pdf"


def test_txt_and_md(tmp_path):
    p = tmp_path / "n.txt"; p.write_text("Plain text content.")
    units = loader.load_document(p, "n.txt")
    assert len(units) == 1 and units[0].page is None
    assert "Plain text" in units[0].text

    m = tmp_path / "r.md"; m.write_text("# Head\n\nBody text.")
    assert "Body text" in loader.load_document(m, "r.md")[0].text


def test_docx(tmp_path):
    import docx
    doc = docx.Document()
    doc.add_paragraph("Para one.")
    doc.add_paragraph("Para two.")
    p = tmp_path / "d.docx"; doc.save(p)
    units = loader.load_document(p, "d.docx")
    assert "Para one" in units[0].text and "Para two" in units[0].text


def test_total_chars(unit):
    assert loader.total_chars([unit("abc"), unit("de")]) == 5
