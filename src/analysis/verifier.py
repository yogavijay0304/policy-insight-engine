"""Programmatic verification of verbatim citations against source chunks."""

from __future__ import annotations

import re

from src.schemas import DocumentChunk, PolicyClaim

_MARKDOWN_DECOR_RE = re.compile(r"[*_`]+")
_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_for_match(text: str) -> str:
    """Normalize whitespace and inline markdown emphasis for reliable quote matching."""
    no_md = _MARKDOWN_DECOR_RE.sub("", text)
    return _WHITESPACE_RE.sub(" ", no_md).strip().lower()


def verify_verbatim_quote(quote: str, source_text: str, min_chars: int = 12) -> bool:
    """Return True if `quote` is meaningfully grounded in `source_text`."""
    norm_quote = _normalize_for_match(quote)
    if len(norm_quote) < min_chars:
        return False
    norm_source = _normalize_for_match(source_text)
    return norm_quote in norm_source


def verify_claims(
    claims: list[PolicyClaim],
    chunk_lookup: dict[str, DocumentChunk],
) -> list[PolicyClaim]:
    """Return copies of claims with `quote_verified` computed against source chunks."""
    verified: list[PolicyClaim] = []
    for claim in claims:
        chunk = chunk_lookup.get(claim.chunk_id)
        is_ok = (
            verify_verbatim_quote(claim.verbatim_quote, chunk.text)
            if chunk is not None
            else False
        )
        verified.append(claim.model_copy(update={"quote_verified": is_ok}))
    return verified
