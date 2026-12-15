"""Document parser and metadata extractor for company policies (.md, .txt, .pdf)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from src.cache import sha256_text
from src.schemas import DocumentMetadata

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}

_TITLE_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)
_EFFECTIVE_DATE_RE = re.compile(
    r"(?:\*{0,2})Effective\s*Date(?:\*{0,2})\s*:\s*(?:\*{0,2})\s*([0-9]{4}-[0-9]{2}-[0-9]{2}|[A-Za-z]+\s+\d{1,2},\s*\d{4})",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(
    r"(?:\*{0,2})Version(?:\*{0,2})\s*:\s*(?:\*{0,2})\s*([^\n\r*]+)",
    re.IGNORECASE,
)
_OWNER_RE = re.compile(
    r"(?:\*{0,2})(?:Owner|Department)(?:\*{0,2})\s*:\s*(?:\*{0,2})\s*([^\n\r*]+)",
    re.IGNORECASE,
)


@dataclass
class ParsedPage:
    """Normalized text extracted from a single logical page."""

    page_number: int
    text: str


def _slugify_doc_id(filename: str) -> str:
    stem = Path(filename).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return f"doc_{slug}" if slug else "doc_unknown"


def _parse_date_string(raw: Optional[str]) -> Optional[date]:
    if not raw:
        return None
    cleaned = raw.strip()
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _extract_metadata(filename: str, full_text: str) -> DocumentMetadata:
    title_match = _TITLE_RE.search(full_text)
    if title_match:
        title = title_match.group(1).strip()
    else:
        first_line = next((ln.strip() for ln in full_text.splitlines() if ln.strip()), filename)
        title = first_line[:120]

    date_match = _EFFECTIVE_DATE_RE.search(full_text)
    effective_date = _parse_date_string(date_match.group(1) if date_match else None)

    version_match = _VERSION_RE.search(full_text)
    version = version_match.group(1).strip() if version_match else None

    owner_match = _OWNER_RE.search(full_text)
    department = owner_match.group(1).strip() if owner_match else None

    return DocumentMetadata(
        doc_id=_slugify_doc_id(filename),
        filename=filename,
        title=title,
        effective_date=effective_date,
        version=version,
        department=department,
        content_hash=sha256_text(full_text),
    )


def _read_text_pages(file_path: Path) -> list[ParsedPage]:
    raw = file_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    # Support optional form-feed page breaks in TXT/MD exports
    parts = [p.strip() for p in raw.split("\f")]
    pages = [
        ParsedPage(page_number=idx + 1, text=part)
        for idx, part in enumerate(parts)
        if part
    ]
    return pages or [ParsedPage(page_number=1, text=raw.strip())]


def _read_pdf_pages(file_path: Path) -> list[ParsedPage]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "PDF parsing requires the pure-Python 'pypdf' package. "
            "Install it with: python -m pip install pypdf"
        ) from exc

    reader = PdfReader(str(file_path))
    pages: list[ParsedPage] = []
    for idx, page in enumerate(reader.pages):
        text = (page.extract_text() or "").replace("\r\n", "\n").strip()
        if text:
            pages.append(ParsedPage(page_number=idx + 1, text=text))
    return pages


def parse_document(file_path: Path) -> tuple[DocumentMetadata, list[ParsedPage]]:
    """Parse a .md, .txt, or .pdf policy file into metadata and pages."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}' for {path.name}")

    pages = _read_pdf_pages(path) if ext == ".pdf" else _read_text_pages(path)
    full_text = "\n\n".join(p.text for p in pages)
    if not full_text.strip():
        raise ValueError(f"Document '{path.name}' contains no extractable text.")

    metadata = _extract_metadata(path.name, full_text)
    return metadata, pages
