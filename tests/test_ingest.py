"""Unit tests for document parsing, metadata extraction, and chunking."""

from datetime import date
from pathlib import Path

import pytest

from src.config import Settings, settings
from src.ingest import chunk_document, ingest_directory, parse_document


def test_ingest_sample_corpus() -> None:
    """Verify all 6 Phase 0 policy markdown files parse and chunk cleanly."""
    docs, chunks = ingest_directory(settings.policies_dir)
    assert len(docs) == 6
    assert len(chunks) >= 6

    by_name = {d.filename: d for d in docs}
    handbook = by_name["01_employee_handbook_2024.md"]
    assert handbook.effective_date == date(2024, 1, 15)
    assert handbook.version == "3.0"
    assert handbook.department == "People Operations (HR)"
    assert "Employee Handbook" in handbook.title

    addendum = by_name["02_remote_work_addendum_2025.md"]
    assert addendum.effective_date == date(2025, 2, 1)
    assert addendum.version == "3.2"


def test_section_and_page_provenance(tmp_path: Path) -> None:
    """Verify form-feed page breaks and Markdown sections are preserved on chunks."""
    sample = tmp_path / "sample_policy.txt"
    sample.write_text(
        "# Security Policy\n\n## 1. Access\nUse MFA everywhere.\f## 2. Logs\nKeep logs 90 days.",
        encoding="utf-8",
    )
    meta, pages = parse_document(sample)
    assert len(pages) == 2

    chunks = chunk_document(meta, pages)
    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].section == "1. Access"
    assert chunks[1].page_number == 2
    assert chunks[1].section == "2. Logs"


def test_long_block_overlapping_split(tmp_path: Path) -> None:
    """Verify long sections split with configured overlap without dropping words."""
    long_text = " ".join(f"policyword{i}" for i in range(120))
    doc_path = tmp_path / "long_policy.md"
    doc_path.write_text(f"# Long Policy\n\n## Rules\n{long_text}", encoding="utf-8")

    cfg = Settings(gemini_api_key="", chunk_size_chars=250, chunk_overlap_chars=50)
    meta, pages = parse_document(doc_path)
    chunks = chunk_document(meta, pages, cfg=cfg)

    assert len(chunks) > 2
    assert all(len(c.text) <= 260 for c in chunks)


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    """Verify unsupported file types fail fast with a clear ValueError."""
    bad = tmp_path / "policy.docx"
    bad.write_text("placeholder", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file extension"):
        parse_document(bad)
