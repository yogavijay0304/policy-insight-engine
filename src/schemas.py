"""Pydantic v2 data contracts for the Policy Insight Engine.

Separates LLM-facing draft schemas (which omit deterministic IDs and verification
flags so the model focuses purely on extraction/reasoning) from enriched domain
models used across retrieval, analysis, evaluation, and the Streamlit UI.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Ingestion & Retrieval Models
# ---------------------------------------------------------------------------


class DocumentMetadata(BaseModel):
    """Metadata describing a parsed company policy document."""

    doc_id: str = Field(..., description="Unique deterministic document identifier.")
    filename: str = Field(..., description="Original file basename.")
    title: str = Field(..., description="Human-readable policy title.")
    effective_date: Optional[date] = Field(
        default=None, description="Effective or last-updated date parsed from document."
    )
    version: Optional[str] = Field(default=None, description="Policy version string.")
    department: Optional[str] = Field(
        default=None, description="Owning department (e.g., HR, InfoSec, Finance)."
    )
    content_hash: str = Field(..., description="SHA-256 hash of normalized text.")


class DocumentChunk(BaseModel):
    """A single retrievable slice of a policy document with provenance."""

    chunk_id: str
    doc_id: str
    filename: str
    section: str = Field(default="General", description="Nearest section heading.")
    page_number: int = Field(default=1, ge=1)
    text: str = Field(..., min_length=1)
    content_hash: str


class RetrievalHit(BaseModel):
    """A retrieved chunk scored by hybrid search."""

    chunk: DocumentChunk
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0


# ---------------------------------------------------------------------------
# Claim Extraction Models
# ---------------------------------------------------------------------------


class ClaimModality(str, Enum):
    """Normative force of an extracted policy statement."""

    REQUIRED = "REQUIRED"
    PROHIBITED = "PROHIBITED"
    ALLOWED = "ALLOWED"
    NUMERIC_LIMIT = "NUMERIC_LIMIT"
    INFORMATIONAL = "INFORMATIONAL"


class PolicyClaimDraft(BaseModel):
    """Schema passed to Gemini Structured Outputs for per-chunk claim extraction."""

    topic: str = Field(
        ...,
        description="Normalized snake_case topic tag (e.g., 'meal_reimbursement_limit', 'pto_accrual').",
    )
    rule_statement: str = Field(
        ...,
        description="Concise, self-contained statement of the rule or obligation.",
    )
    subject_scope: str = Field(
        ...,
        description="Who/where this applies to (e.g., 'All full-time US employees', 'Contractors').",
    )
    effective_date: Optional[str] = Field(
        default=None,
        description="Effective date or timeframe if stated in the rule or header (YYYY-MM-DD or text).",
    )
    modality: ClaimModality
    numeric_value: Optional[str] = Field(
        default=None,
        description="Key threshold or quantity if applicable (e.g., '$50/day', '15 days', '90 days').",
    )
    verbatim_quote: str = Field(
        ...,
        description="Exact verbatim substring copied from the source chunk supporting this claim.",
    )


class PolicyClaimExtractionBatch(BaseModel):
    """Container for extracting multiple claims in one Gemini API call."""

    claims: list[PolicyClaimDraft] = Field(default_factory=list)


class PolicyClaim(PolicyClaimDraft):
    """Enriched policy claim linked to exact source provenance and verification."""

    claim_id: str
    doc_id: str
    filename: str
    chunk_id: str
    page_or_section: str
    quote_verified: bool = Field(
        default=False,
        description="True when verbatim_quote is programmatically verified inside source chunk.",
    )


# ---------------------------------------------------------------------------
# Contradiction Detection Models
# ---------------------------------------------------------------------------


class ConflictStatus(str, Enum):
    """Classification of relationship across clustered cross-document claims."""

    CONTRADICTION = "CONTRADICTION"
    TEMPORAL_UPDATE = "TEMPORAL_UPDATE"
    SCOPE_DIFFERENCE = "SCOPE_DIFFERENCE"
    AMBIGUOUS_OVERLAP = "AMBIGUOUS_OVERLAP"
    CONSENSUS = "CONSENSUS"


class ConflictSeverity(str, Enum):
    """Business/compliance risk severity of a detected policy discrepancy."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    NONE = "NONE"


class ConflictJudgmentDraft(BaseModel):
    """Schema passed to Gemini Structured Outputs for evaluating a topic cluster."""

    status: ConflictStatus
    severity: ConflictSeverity
    summary: str = Field(
        ...,
        description="One-sentence summary of the alignment or discrepancy.",
    )
    reasoning: str = Field(
        ...,
        description="Detailed explanation referencing exact scopes, dates, and rules.",
    )
    recommended_resolution: Optional[str] = Field(
        default=None,
        description="Actionable step for HR/Legal/InfoSec if status is CONTRADICTION or AMBIGUOUS_OVERLAP.",
    )


class ClaimEvidence(BaseModel):
    """Source-grounded evidence snippet attached to a ConflictReport."""

    claim_id: str
    doc_id: str
    filename: str
    page_or_section: str
    subject_scope: str
    effective_date: Optional[str] = None
    rule_statement: str
    verbatim_quote: str
    quote_verified: bool = False


class ConflictReport(ConflictJudgmentDraft):
    """Complete cross-document conflict analysis record for UI and evaluation."""

    conflict_id: str
    topic: str
    evidence: list[ClaimEvidence] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Synthesis, Q&A, and Evaluation Models
# ---------------------------------------------------------------------------


class ExecutiveBrief(BaseModel):
    """Corpus-wide executive policy summary."""

    total_documents: int
    total_claims: int
    consensus_points: list[str] = Field(default_factory=list)
    critical_contradictions: list[str] = Field(default_factory=list)
    temporal_updates: list[str] = Field(default_factory=list)
    scope_variations: list[str] = Field(default_factory=list)
    policy_gaps: list[str] = Field(default_factory=list)


class Citation(BaseModel):
    """Verified citation attached to a Q&A response."""

    doc_id: str
    filename: str
    page_or_section: str
    verbatim_quote: str
    quote_verified: bool = False


class GroundedAnswer(BaseModel):
    """Q&A response that explicitly surfaces relevant policy conflicts."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    related_conflicts: list[ConflictReport] = Field(default_factory=list)
    has_unresolved_conflict: bool = False


class EvalCase(BaseModel):
    """Single labeled benchmark case for evaluating contradiction detection."""

    case_id: str
    topic: str
    description: str
    claim_a: PolicyClaim
    claim_b: PolicyClaim
    expected_status: ConflictStatus


class EvalMetrics(BaseModel):
    """Aggregate benchmark metrics reported by the evaluation suite."""

    total_cases: int
    contradiction_precision: float
    contradiction_recall: float
    contradiction_f1: float
    scope_false_positive_rate: float
    citation_faithfulness_rate: float
    avg_latency_ms: float
