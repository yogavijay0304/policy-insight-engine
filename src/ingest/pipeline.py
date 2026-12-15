"""End-to-end ingestion helpers for loading policy files or directories."""

from __future__ import annotations

from pathlib import Path

from src.config import Settings, settings
from src.ingest.chunker import chunk_document
from src.ingest.parser import SUPPORTED_EXTENSIONS, parse_document
from src.schemas import DocumentChunk, DocumentMetadata


def ingest_files(
    paths: list[Path],
    cfg: Settings = settings,
) -> tuple[list[DocumentMetadata], list[DocumentChunk]]:
    """Parse and chunk an explicit list of policy files."""
    all_docs: list[DocumentMetadata] = []
    all_chunks: list[DocumentChunk] = []

    for path in sorted(paths, key=lambda p: p.name.lower()):
        metadata, pages = parse_document(path)
        chunks = chunk_document(metadata, pages, cfg=cfg)
        all_docs.append(metadata)
        all_chunks.extend(chunks)

    return all_docs, all_chunks


def ingest_directory(
    directory: Path | None = None,
    cfg: Settings = settings,
) -> tuple[list[DocumentMetadata], list[DocumentChunk]]:
    """Discover and ingest all supported policy documents in a folder."""
    target_dir = Path(directory or cfg.policies_dir)
    if not target_dir.exists():
        raise FileNotFoundError(f"Policy directory not found: {target_dir}")

    files = [
        p
        for p in target_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return ingest_files(files, cfg=cfg)
