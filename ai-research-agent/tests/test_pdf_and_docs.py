import io

import pytest

from app.reports.pdf_export import markdown_to_pdf
from app.tools.documents import DocumentError, extract_text

MD = """# Research Report: Test & <Topic>

## Executive Summary
Solar grew fast [S1]. **Bold** text and a [link](https://example.com/a?x=1&y=2).

## Key Findings
- First point [S1]
- Second point with unicode \u2014 \u201cquotes\u201d \u0627\u0631\u062f\u0648
1. numbered item

## References
- **[S1]** [Example](https://example.com)
"""


def test_pdf_is_valid_and_has_text():
    pdf = markdown_to_pdf(MD)
    assert pdf.startswith(b"%PDF")

    from pypdf import PdfReader

    text = "".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert "Executive Summary" in text and "Solar grew fast" in text


def test_pdf_empty_input():
    assert markdown_to_pdf("").startswith(b"%PDF")


def test_pdf_page_limit_enforced(monkeypatch):
    monkeypatch.setattr("app.reports.pdf_export.MAX_PDF_PAGES", 1)

    md = "\n".join(f"## Section {i}" for i in range(100))

    with pytest.raises(ValueError, match="PDF page limit exceeded"):
        markdown_to_pdf(md)


def test_extract_txt_and_pdf_and_docx():
    assert "hello world" in extract_text(
        "a.txt", b"hello world, this is a long enough text"
    )

    pdf = markdown_to_pdf(
        "# Title\n\nThis is a paragraph inside an uploaded pdf document."
    )
    assert "uploaded pdf" in extract_text("b.pdf", pdf)

    import docx

    d = docx.Document()
    d.add_paragraph("Quarterly numbers look strong for the retail division.")
    buf = io.BytesIO()
    d.save(buf)
    assert "retail division" in extract_text("c.docx", buf.getvalue())


def test_bad_files_rejected():
    with pytest.raises(DocumentError):
        extract_text("x.exe", b"abc")

    with pytest.raises(DocumentError):
        extract_text("empty.txt", b"  ")

    with pytest.raises(DocumentError):
        extract_text("broken.pdf", b"not a pdf at all")
