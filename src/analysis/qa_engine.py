"""Conflict-aware, citation-verified Q&A engine over retrieved policy chunks."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.analysis.claim_extractor import StructuredLLM
from src.analysis.prompts import QA_SYSTEM, build_qa_prompt
from src.analysis.verifier import verify_verbatim_quote
from src.retrieval.hybrid import HybridRetriever, tokenize_policy_text
from src.schemas import (
    Citation,
    ConflictReport,
    ConflictStatus,
    GroundedAnswer,
    RetrievalHit,
)


class _CitationDraft(BaseModel):
    filename: str
    page_or_section: str
    verbatim_quote: str


class _GroundedAnswerDraft(BaseModel):
    answer: str = Field(..., description="Clear answer citing sources inline.")
    citations: list[_CitationDraft] = Field(default_factory=list)


def _find_related_conflicts(
    question: str,
    hits: list[RetrievalHit],
    conflict_reports: list[ConflictReport],
) -> list[ConflictReport]:
    """Select ConflictReports relevant to the user's question and retrieved docs."""
    if not conflict_reports:
        return []

    retrieved_doc_ids = {h.chunk.doc_id for h in hits}
    q_tokens = set(tokenize_policy_text(question))
    hit_tokens = set()
    for h in hits:
        hit_tokens.update(tokenize_policy_text(f"{h.chunk.section} {h.chunk.text}"))

    related: list[ConflictReport] = []
    for report in conflict_reports:
        ev_doc_ids = {ev.doc_id for ev in report.evidence}
        if not (ev_doc_ids & retrieved_doc_ids):
            continue

        report_tokens = set(
            tokenize_policy_text(f"{report.topic.replace('_', ' ')} {report.summary}")
        )
        # Require either direct query token overlap or strong overlap with retrieved evidence
        if (q_tokens & report_tokens) or len(hit_tokens & report_tokens) >= 3:
            related.append(report)

    return related


class PolicyQAEngine:
    """Answers policy questions with verified citations and conflict alerts."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: StructuredLLM,
        conflict_reports: list[ConflictReport] | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.conflict_reports = conflict_reports or []

    def answer_question(
        self,
        question: str,
        top_k_per_doc: int | None = None,
        max_total: int | None = None,
    ) -> GroundedAnswer:
        """Retrieve diverse policy chunks, attach conflict warnings, and verify citations."""
        hits = self.retriever.search(
            question,
            top_k_per_doc=top_k_per_doc,
            max_total=max_total,
        )
        if not hits:
            return GroundedAnswer(
                question=question,
                answer="No relevant policy excerpts were found in the indexed corpus.",
                citations=[],
                related_conflicts=[],
                has_unresolved_conflict=False,
            )

        related_conflicts = _find_related_conflicts(
            question, hits, self.conflict_reports
        )
        prompt = build_qa_prompt(question, hits, related_conflicts)
        draft = self.llm_client.generate_structured(
            prompt=prompt,
            response_schema=_GroundedAnswerDraft,
            system_instruction=QA_SYSTEM,
            temperature=0.0,
        )

        # Map filename -> chunks to verify verbatim citations programmatically
        chunks_by_file: dict[str, list[RetrievalHit]] = {}
        for hit in hits:
            chunks_by_file.setdefault(hit.chunk.filename, []).append(hit)

        verified_citations: list[Citation] = []
        for c_draft in draft.citations:
            candidate_hits = chunks_by_file.get(c_draft.filename) or hits
            matched_doc_id = candidate_hits[0].chunk.doc_id
            quote_ok = any(
                verify_verbatim_quote(c_draft.verbatim_quote, h.chunk.text)
                for h in candidate_hits
            )
            verified_citations.append(
                Citation(
                    doc_id=matched_doc_id,
                    filename=c_draft.filename,
                    page_or_section=c_draft.page_or_section,
                    verbatim_quote=c_draft.verbatim_quote,
                    quote_verified=quote_ok,
                )
            )

        has_unresolved = any(
            rep.status in {ConflictStatus.CONTRADICTION, ConflictStatus.AMBIGUOUS_OVERLAP}
            for rep in related_conflicts
        )

        return GroundedAnswer(
            question=question,
            answer=draft.answer,
            citations=verified_citations,
            related_conflicts=related_conflicts,
            has_unresolved_conflict=has_unresolved,
        )
