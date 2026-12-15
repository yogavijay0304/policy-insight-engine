"""Centralized prompt templates for claim extraction, conflict detection, and Q&A."""

from __future__ import annotations

from src.schemas import ConflictReport, DocumentMetadata, DocumentChunk, PolicyClaim, RetrievalHit

CLAIM_EXTRACTION_SYSTEM = """You are a precise corporate policy analyst.
Extract atomic, verifiable policy rules from the provided document chunk.

Guidelines:
- Use concise, canonical snake_case `topic` names so related rules across documents match.
  Prefer standard names when applicable:
  pto_accrual, onsite_attendance, core_collaboration_hours, home_office_stipend,
  meal_reimbursement_limit, alcohol_reimbursement, expense_submission_window,
  parental_leave, byod_device_policy, removable_media_usb, generative_ai_usage,
  security_incident_reporting, mfa_requirement, log_retention.
- Always identify `subject_scope` explicitly (e.g., "All full-time US employees",
  "Full-time EU employees", "Independent contractors", "External client meals").
- Inherit `effective_date` from the document metadata unless the chunk states a newer date.
- Copy `verbatim_quote` EXACTLY from the chunk text without paraphrasing.
- If a chunk only contains document headers/metadata with no actionable rule, return an empty list."""


def build_claim_extraction_prompt(
    doc_meta: DocumentMetadata,
    chunk: DocumentChunk,
) -> str:
    """Format a chunk and its document provenance for structured claim extraction."""
    eff = doc_meta.effective_date.isoformat() if doc_meta.effective_date else "Unknown"
    return (
        f"Document Filename: {doc_meta.filename}\n"
        f"Document Title: {doc_meta.title}\n"
        f"Document Effective Date: {eff}\n"
        f"Document Version: {doc_meta.version or 'Unknown'}\n"
        f"Department: {doc_meta.department or 'Unknown'}\n"
        f"Section: {chunk.section} (Page {chunk.page_number})\n\n"
        f"--- CHUNK TEXT ---\n{chunk.text}\n--- END CHUNK ---"
    )


CONFLICT_ANALYSIS_SYSTEM = """You are a senior legal & compliance policy auditor.
Compare policy claims grouped under the same topic from different documents and classify their relationship.

Classification Rules (CRITICAL — avoid false positives):
1. CONTRADICTION: Two active policies apply to the SAME or overlapping `subject_scope`
   without a superseding date/clause, and state incompatible rules, limits, or obligations.
2. TEMPORAL_UPDATE: A newer policy explicitly supersedes or updates an older policy
   for the same scope (e.g., "explicitly supersedes Section 2 of the 2024 Handbook").
3. SCOPE_DIFFERENCE: Rules differ ONLY because they apply to distinct populations,
   regions, or situations (e.g., US vs EU employees, FTEs vs contractors, client meals vs internal meals).
   These are NOT contradictions. Set severity to NONE or LOW.
4. AMBIGUOUS_OVERLAP: Policies partially overlap or leave unclear whether an exception
   overrides a blanket rule (e.g., enterprise AI allowance vs third-party AI ban).
5. CONSENSUS: Documents reinforce compatible or identical rules. Set severity to NONE."""


def build_conflict_analysis_prompt(topic: str, claims: list[PolicyClaim]) -> str:
    """Format a cross-document topic cluster for conflict classification."""
    lines = [f"Topic Cluster: {topic}", f"Claims ({len(claims)}):", ""]
    for i, c in enumerate(claims, start=1):
        lines.extend(
            [
                f"[{i}] Document: {c.filename} ({c.page_or_section})",
                f"    Effective Date: {c.effective_date or 'Unknown'}",
                f"    Subject Scope: {c.subject_scope}",
                f"    Modality: {c.modality.value} | Numeric: {c.numeric_value or 'N/A'}",
                f"    Rule: {c.rule_statement}",
                f'    Verbatim Quote: "{c.verbatim_quote}"',
                "",
            ]
        )
    return "\n".join(lines)


QA_SYSTEM = """You are an accurate enterprise policy assistant.
Answer the user's question strictly using the provided policy excerpts and detected conflicts.

Rules:
- Cite sources inline using [filename, section/page].
- Provide exact verbatim quotes from the excerpts in `citations`.
- If the retrieved excerpts contain an active CONTRADICTION or AMBIGUOUS_OVERLAP,
  explicitly warn the user and explain both sides rather than picking one arbitrarily.
- If a policy was superseded by a TEMPORAL_UPDATE, state the current active rule clearly.
- If the answer is not in the excerpts, say so honestly."""


def build_qa_prompt(
    question: str,
    hits: list[RetrievalHit],
    related_conflicts: list[ConflictReport],
) -> str:
    """Format retrieved chunks and relevant conflict reports for grounded Q&A."""
    parts = [f"User Question: {question}", "", "=== RETRIEVED POLICY EXCERPTS ==="]
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        parts.append(
            f"[Excerpt {i}] {c.filename} | {c.section} (p. {c.page_number})\n{c.text}\n"
        )

    if related_conflicts:
        parts.append("=== DETECTED CROSS-DOCUMENT FINDINGS ===")
        for rep in related_conflicts:
            parts.append(
                f"- [{rep.status.value} | {rep.severity.value}] Topic={rep.topic}: "
                f"{rep.summary} ({rep.reasoning})"
            )

    return "\n".join(parts)
