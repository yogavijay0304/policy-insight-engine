"""Unit tests for Phase 3 analysis: quote verification, clustering, conflict detection, Q&A."""

import hashlib
from datetime import date

from src.analysis import (
    PolicyQAEngine,
    build_executive_brief,
    cluster_claims_by_topic,
    detect_conflicts,
    extract_claims_from_chunk,
    filter_cross_document_clusters,
    verify_verbatim_quote,
)
from src.analysis.qa_engine import _CitationDraft, _GroundedAnswerDraft
from src.cache import sha256_text
from src.config import settings
from src.ingest import ingest_directory
from src.retrieval import HybridRetriever, tokenize_policy_text
from src.schemas import (
    ClaimModality,
    ConflictJudgmentDraft,
    ConflictSeverity,
    ConflictStatus,
    DocumentChunk,
    DocumentMetadata,
    PolicyClaim,
    PolicyClaimDraft,
    PolicyClaimExtractionBatch,
)


class _FakeAnalysisLLM:
    """Deterministic offline double supporting all Phase 3 structured schemas."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate_structured(
        self,
        prompt: str,
        response_schema: type,
        system_instruction: str = "",
        temperature: float = 0.0,
        use_cache: bool = True,
    ):
        name = response_schema.__name__
        self.calls.append(name)

        if response_schema is PolicyClaimExtractionBatch:
            return PolicyClaimExtractionBatch(
                claims=[
                    PolicyClaimDraft(
                        topic="meal_reimbursement_limit",
                        rule_statement="Meals during travel are capped at $50/day.",
                        subject_scope="All full-time US employees",
                        effective_date=None,
                        modality=ClaimModality.NUMERIC_LIMIT,
                        numeric_value="$50/day",
                        verbatim_quote="Employees traveling on approved company business may expense up to $50 per day for meals",
                    ),
                    PolicyClaimDraft(
                        topic="meal_reimbursement_limit",
                        rule_statement="Hallucinated breakfast rule.",
                        subject_scope="All staff",
                        effective_date=None,
                        modality=ClaimModality.ALLOWED,
                        numeric_value=None,
                        verbatim_quote="This exact sentence is completely fabricated and not in the chunk.",
                    ),
                ]
            )

        if response_schema is ConflictJudgmentDraft:
            lower = prompt.lower()
            if "meal_reimbursement" in lower:
                return ConflictJudgmentDraft(
                    status=ConflictStatus.CONTRADICTION,
                    severity=ConflictSeverity.HIGH,
                    summary="Handbook sets $50/day while Travel Policy sets $75/day.",
                    reasoning="Same employee scope with conflicting numeric caps.",
                    recommended_resolution="Standardize on $75/day in the Handbook.",
                )
            if "pto_accrual" in lower:
                return ConflictJudgmentDraft(
                    status=ConflictStatus.SCOPE_DIFFERENCE,
                    severity=ConflictSeverity.NONE,
                    summary="US employees accrue 15 days; EU employees receive 28 days.",
                    reasoning="Distinct legal entity scopes (US vs EU).",
                    recommended_resolution=None,
                )
            if "onsite_attendance" in lower:
                return ConflictJudgmentDraft(
                    status=ConflictStatus.TEMPORAL_UPDATE,
                    severity=ConflictSeverity.LOW,
                    summary="2025 Addendum updates onsite requirement from 3 days to 2 days.",
                    reasoning="2025 addendum explicitly supersedes 2024 handbook Section 2.",
                    recommended_resolution=None,
                )
            return ConflictJudgmentDraft(
                status=ConflictStatus.CONSENSUS,
                severity=ConflictSeverity.NONE,
                summary="Both documents require 24-hour incident reporting.",
                reasoning="Identical rule across handbooks.",
                recommended_resolution=None,
            )

        if response_schema is _GroundedAnswerDraft:
            return _GroundedAnswerDraft(
                answer=(
                    "There is an active conflict: the 2024 Handbook caps meals at $50/day "
                    "[01_employee_handbook_2024.md], while the Travel Policy allows $75/day "
                    "[03_travel_and_expense_policy.md]."
                ),
                citations=[
                    _CitationDraft(
                        filename="01_employee_handbook_2024.md",
                        page_or_section="3. Business Travel & Meal Reimbursements (p. 1)",
                        verbatim_quote="may expense up to $50 per day for meals",
                    ),
                    _CitationDraft(
                        filename="03_travel_and_expense_policy.md",
                        page_or_section="1. Daily Meal Allowances (p. 1)",
                        verbatim_quote="daily meal per diem of up to $75 per day",
                    ),
                ],
            )

        raise AssertionError(f"Unexpected schema requested: {name}")


class _KeywordHashEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 64
            for tok in tokenize_policy_text(text):
                digest = hashlib.md5(tok.encode("utf-8")).digest()
                vec[int.from_bytes(digest[:2], "little") % 64] += 1.0
            vectors.append(vec)
        return vectors


def _make_claim(
    claim_id: str,
    doc_id: str,
    topic: str,
    scope: str,
    rule: str,
    eff: str = "2024-01-15",
    quote_verified: bool = True,
) -> PolicyClaim:
    return PolicyClaim(
        claim_id=claim_id,
        doc_id=doc_id,
        filename=f"{doc_id}.md",
        chunk_id=f"{doc_id}_c001",
        page_or_section="Section 1 (p. 1)",
        topic=topic,
        rule_statement=rule,
        subject_scope=scope,
        effective_date=eff,
        modality=ClaimModality.REQUIRED,
        numeric_value=None,
        verbatim_quote=rule,
        quote_verified=quote_verified,
    )


def test_verify_verbatim_quote_handles_markdown_and_rejects_hallucinations() -> None:
    """Verify markdown emphasis stripping and rejection of ungrounded/too-short quotes."""
    source = "Employees traveling on approved company business may expense up to **$50 per day** for meals."
    assert verify_verbatim_quote("may expense up to $50 per day for meals", source) is True
    assert verify_verbatim_quote("may expense up to $100 per day", source) is False
    assert verify_verbatim_quote("$50", source) is False


def test_topic_clustering_merges_reordered_topics_and_filters_single_doc() -> None:
    """Verify reordered topic tags merge and single-document topics are filtered out."""
    claims = [
        _make_claim("c1", "doc_a", "removable_media_usb", "All staff", "USB drives banned."),
        _make_claim("c2", "doc_b", "usb-removable-media", "Contractors", "Encrypted USB allowed."),
        _make_claim("c3", "doc_c", "home_office_stipend", "New hires", "$750 stipend."),
    ]
    clusters = cluster_claims_by_topic(claims)
    assert len(clusters) == 2

    cross_doc = filter_cross_document_clusters(clusters)
    assert len(cross_doc) == 1
    only_group = next(iter(cross_doc.values()))
    assert len(only_group) == 2


def test_extract_claims_attaches_provenance_and_verifies_quotes() -> None:
    """Verify claim extraction inherits effective_date and flags ungrounded quotes."""
    meta = DocumentMetadata(
        doc_id="doc_handbook",
        filename="01_employee_handbook_2024.md",
        title="Employee Handbook",
        effective_date=date(2024, 1, 15),
        version="3.0",
        department="HR",
        content_hash="abc",
    )
    chunk_text = (
        "Employees traveling on approved company business may expense up to **$50 per day** for meals."
    )
    chunk = DocumentChunk(
        chunk_id="doc_handbook_c001",
        doc_id="doc_handbook",
        filename="01_employee_handbook_2024.md",
        section="Travel & Meals",
        page_number=1,
        text=chunk_text,
        content_hash=sha256_text(chunk_text),
    )
    llm = _FakeAnalysisLLM()
    claims = extract_claims_from_chunk(chunk, meta, llm)

    assert len(claims) == 2
    assert claims[0].effective_date == "2024-01-15"
    assert claims[0].quote_verified is True
    assert claims[1].quote_verified is False


def test_detect_conflicts_and_executive_brief_ordering() -> None:
    """Verify conflict sorting priority and deterministic ExecutiveBrief generation."""
    docs = [
        DocumentMetadata(
            doc_id="doc_1",
            filename="doc_1.md",
            title="Doc 1",
            content_hash="h1",
        ),
        DocumentMetadata(
            doc_id="doc_2",
            filename="doc_2.md",
            title="Doc 2",
            content_hash="h2",
        ),
    ]
    claims = [
        _make_claim("c1", "doc_1", "security_incident_reporting", "All", "Report in 24 hours."),
        _make_claim("c2", "doc_2", "security_incident_reporting", "All", "Report in 24 hours."),
        _make_claim("c3", "doc_1", "pto_accrual", "US FTEs", "15 days PTO."),
        _make_claim("c4", "doc_2", "pto_accrual", "EU FTEs", "28 days PTO."),
        _make_claim("c5", "doc_1", "onsite_attendance", "All FTEs", "3 days onsite.", "2024-01-15"),
        _make_claim("c6", "doc_2", "onsite_attendance", "All FTEs", "2 days onsite.", "2025-02-01"),
        _make_claim("c7", "doc_1", "meal_reimbursement_limit", "All FTEs", "$50/day"),
        _make_claim("c8", "doc_2", "meal_reimbursement_limit", "All FTEs", "$75/day"),
        _make_claim("c9", "doc_2", "parental_leave", "EU FTEs", "20 weeks leave", quote_verified=False),
    ]

    llm = _FakeAnalysisLLM()
    reports = detect_conflicts(claims, llm)
    assert [r.status for r in reports] == [
        ConflictStatus.CONTRADICTION,
        ConflictStatus.TEMPORAL_UPDATE,
        ConflictStatus.SCOPE_DIFFERENCE,
        ConflictStatus.CONSENSUS,
    ]

    brief = build_executive_brief(docs, claims, reports)
    assert brief.total_documents == 2
    assert brief.total_claims == 9
    assert len(brief.critical_contradictions) == 1
    assert len(brief.temporal_updates) == 1
    assert len(brief.scope_variations) == 1
    assert len(brief.consensus_points) == 1
    assert any("parental_leave" in g for g in brief.policy_gaps)
    assert any("failed verbatim quote verification" in g for g in brief.policy_gaps)


def test_policy_qa_engine_flags_unresolved_conflict_and_verifies_citations() -> None:
    """Verify Q&A attaches relevant conflict alerts and verifies verbatim citations."""
    _docs, chunks = ingest_directory(settings.policies_dir)
    retriever = HybridRetriever(chunks=chunks, embedder=_KeywordHashEmbedder())
    llm = _FakeAnalysisLLM()

    meal_claims = [
        _make_claim("c1", "doc_01_employee_handbook_2024", "meal_reimbursement_limit", "FTEs", "$50/day"),
        _make_claim("c2", "doc_03_travel_and_expense_policy", "meal_reimbursement_limit", "FTEs", "$75/day"),
    ]
    reports = detect_conflicts(meal_claims, llm)

    qa = PolicyQAEngine(retriever=retriever, llm_client=llm, conflict_reports=reports)
    result = qa.answer_question("What is the daily meal reimbursement allowance?")

    assert result.has_unresolved_conflict is True
    assert len(result.related_conflicts) == 1
    assert len(result.citations) == 2
    assert all(c.quote_verified for c in result.citations)
