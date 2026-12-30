from app.reports.formatter import (
    assemble_report,
    format_references,
    strip_invalid_citations,
)


def test_references_use_real_sources():
    refs = format_references([{"id": 1, "title": "Example", "url": "https://example.com"}])
    assert "[S1]" in refs and "https://example.com" in refs


def test_document_reference_has_no_link():
    refs = format_references([{"id": 2, "title": "plan.pdf", "url": "uploaded:plan.pdf", "type": "document"}])
    assert "plan.pdf (uploaded document)" in refs and "](" not in refs


def test_report_has_title_and_refs():
    out = assemble_report("Topic", "## Executive Summary\nHi [S1]", [{"id": 1, "title": "", "url": "https://a.io"}])
    assert out.startswith("# Research Report: Topic") and "## References" in out


def test_no_sources():
    assert "No sources" in format_references([])


def test_invalid_citations_removed():
    assert strip_invalid_citations("A [S1] B [S99].", {1}) == "A [S1] B ."
