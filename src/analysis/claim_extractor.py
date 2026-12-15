"""Structured policy claim extraction with deterministic provenance & quote verification."""

from __future__ import annotations

from typing import Protocol, Type, TypeVar

from pydantic import BaseModel

from src.analysis.prompts import CLAIM_EXTRACTION_SYSTEM, build_claim_extraction_prompt
from src.analysis.verifier import verify_verbatim_quote
from src.schemas import (
    DocumentChunk,
    DocumentMetadata,
    PolicyClaim,
    PolicyClaimExtractionBatch,
)

T = TypeVar("T", bound=BaseModel)


class StructuredLLM(Protocol):
    """Protocol satisfied by GeminiClient and offline test doubles."""

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: str = "",
        temperature: float = 0.0,
        use_cache: bool = True,
    ) -> T:
        ...


def extract_claims_from_chunk(
    chunk: DocumentChunk,
    doc_meta: DocumentMetadata,
    llm_client: StructuredLLM,
) -> list[PolicyClaim]:
    """Extract and verify atomic PolicyClaim records from a single DocumentChunk."""
    if len(chunk.text.strip()) < 40:
        return []

    prompt = build_claim_extraction_prompt(doc_meta, chunk)
    batch = llm_client.generate_structured(
        prompt=prompt,
        response_schema=PolicyClaimExtractionBatch,
        system_instruction=CLAIM_EXTRACTION_SYSTEM,
        temperature=0.0,
    )

    default_eff = doc_meta.effective_date.isoformat() if doc_meta.effective_date else None
    page_or_section = f"{chunk.section} (p. {chunk.page_number})"

    claims: list[PolicyClaim] = []
    for idx, draft in enumerate(batch.claims, start=1):
        effective_date = draft.effective_date or default_eff
        quote_ok = verify_verbatim_quote(draft.verbatim_quote, chunk.text)
        claims.append(
            PolicyClaim(
                **draft.model_copy(update={"effective_date": effective_date}).model_dump(),
                claim_id=f"{chunk.chunk_id}_clm{idx:02d}",
                doc_id=chunk.doc_id,
                filename=chunk.filename,
                chunk_id=chunk.chunk_id,
                page_or_section=page_or_section,
                quote_verified=quote_ok,
            )
        )
    return claims


def extract_claims_corpus(
    docs: list[DocumentMetadata],
    chunks: list[DocumentChunk],
    llm_client: StructuredLLM,
) -> list[PolicyClaim]:
    """Extract verified PolicyClaims across all ingested chunks."""
    doc_by_id = {doc.doc_id: doc for doc in docs}
    all_claims: list[PolicyClaim] = []

    for chunk in chunks:
        doc_meta = doc_by_id.get(chunk.doc_id)
        if doc_meta is None:
            continue
        all_claims.extend(extract_claims_from_chunk(chunk, doc_meta, llm_client))

    return all_claims
