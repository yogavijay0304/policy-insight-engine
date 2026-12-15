"""Section-aware overlapping chunker preserving policy provenance."""

from __future__ import annotations

import re

from src.cache import sha256_text
from src.config import Settings, settings
from src.ingest.parser import ParsedPage
from src.schemas import DocumentChunk, DocumentMetadata

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")


def _split_paragraphs_with_sections(text: str, initial_section: str) -> list[tuple[str, str]]:
    """Split text into (section_name, paragraph_block) pairs."""
    blocks: list[tuple[str, str]] = []
    current_section = initial_section
    buffer: list[str] = []

    def _flush() -> None:
        joined = "\n".join(buffer).strip()
        if joined:
            blocks.append((current_section, joined))
        buffer.clear()

    for line in text.splitlines():
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            _flush()
            current_section = heading_match.group(2).strip()
            buffer.append(line)
        elif not line.strip():
            _flush()
        else:
            buffer.append(line)
    _flush()
    return blocks


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a single long block into overlapping windows at whitespace boundaries."""
    if len(text) <= max_chars:
        return [text]

    slices: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            ws = text.rfind(" ", start + max_chars // 2, end)
            if ws > start:
                end = ws
        piece = text[start:end].strip()
        if piece:
            slices.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return slices


def chunk_document(
    metadata: DocumentMetadata,
    pages: list[ParsedPage],
    cfg: Settings = settings,
) -> list[DocumentChunk]:
    """Chunk parsed policy pages while preserving section headings and page numbers."""
    chunks: list[DocumentChunk] = []
    current_section = metadata.title
    chunk_counter = 0

    for page in pages:
        sec_blocks = _split_paragraphs_with_sections(page.text, current_section)
        if not sec_blocks:
            continue

        grouped_text = ""
        grouped_section = sec_blocks[0][0]

        def _emit(section_name: str, body: str) -> None:
            nonlocal chunk_counter
            for piece in _split_long_text(
                body, cfg.chunk_size_chars, cfg.chunk_overlap_chars
            ):
                chunk_counter += 1
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{metadata.doc_id}_c{chunk_counter:03d}",
                        doc_id=metadata.doc_id,
                        filename=metadata.filename,
                        section=section_name,
                        page_number=page.page_number,
                        text=piece,
                        content_hash=sha256_text(piece),
                    )
                )

        for section_name, block_text in sec_blocks:
            current_section = section_name
            is_bare_heading = (
                grouped_text
                and "\n" not in grouped_text
                and bool(_HEADING_RE.match(grouped_text))
            )
            if is_bare_heading:
                # Merge a standalone heading (e.g. document title) into the next section
                grouped_text = f"{grouped_text}\n\n{block_text}"
                grouped_section = section_name
            elif grouped_text and section_name != grouped_section:
                _emit(grouped_section, grouped_text)
                grouped_text = block_text
                grouped_section = section_name
            elif not grouped_text:
                grouped_text = block_text
                grouped_section = section_name
            elif len(grouped_text) + 2 + len(block_text) <= cfg.chunk_size_chars:
                grouped_text = f"{grouped_text}\n\n{block_text}"
            else:
                _emit(grouped_section, grouped_text)
                overlap_tail = (
                    grouped_text[-cfg.chunk_overlap_chars :].lstrip()
                    if cfg.chunk_overlap_chars > 0
                    else ""
                )
                grouped_text = f"{overlap_tail}\n\n{block_text}".strip() if overlap_tail else block_text
                grouped_section = section_name

        if grouped_text:
            _emit(grouped_section, grouped_text)

    return chunks
