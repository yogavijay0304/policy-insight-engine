"""Unit tests for core Pydantic schemas and configuration defaults."""

from src.config import Settings
from src.schemas import (
    ClaimModality,
    ConflictReport,
    ConflictSeverity,
    ConflictStatus,
    PolicyClaim,
    PolicyClaimDraft,
)


def test_settings_defaults() -> None:
    """Verify default settings load cleanly and strip placeholder/quoted API keys."""
    cfg = Settings(gemini_api_key="")
    assert cfg.embedding_dimensions == 768
    assert cfg.rpm_limit >= 1
    assert cfg.chunk_size_chars > cfg.chunk_overlap_chars

    placeholder_cfg = Settings(gemini_api_key="your_gemini_api_key_here")
    assert placeholder_cfg.gemini_api_key == ""

    quoted_cfg = Settings(gemini_api_key=' "AIzaTestKey123" ')
    assert quoted_cfg.gemini_api_key == "AIzaTestKey123"

    retired_model_cfg = Settings(gemini_api_key="", gemini_generation_model="gemini-2.5-flash")
    assert retired_model_cfg.gemini_generation_model == "gemini-3.5-flash-lite"


def test_policy_claim_roundtrip() -> None:
    """Verify PolicyClaim serialization and enum validation."""
    draft = PolicyClaimDraft(
        topic="meal_reimbursement_limit",
        rule_statement="Daily meal reimbursement is capped at $50 per day.",
        subject_scope="All full-time employees",
        effective_date="2024-01-15",
        modality=ClaimModality.NUMERIC_LIMIT,
        numeric_value="$50/day",
        verbatim_quote="Employees may expense up to $50 per day for meals during business travel.",
    )
    claim = PolicyClaim(
        **draft.model_dump(),
        claim_id="clm_001",
        doc_id="doc_handbook_2024",
        filename="01_employee_handbook_2024.md",
        chunk_id="chk_001",
        page_or_section="Travel & Meals (p. 1)",
        quote_verified=True,
    )
    assert claim.modality == ClaimModality.NUMERIC_LIMIT
    assert claim.quote_verified is True


def test_conflict_report_construction() -> None:
    """Verify ConflictReport validates status and severity enums."""
    report = ConflictReport(
        conflict_id="cnf_001",
        topic="meal_reimbursement_limit",
        status=ConflictStatus.CONTRADICTION,
        severity=ConflictSeverity.HIGH,
        summary="2024 Handbook caps meals at $50/day while Travel Policy sets $75/day.",
        reasoning="Both apply to full-time employees without a superseding effective date clause.",
        recommended_resolution="Align both documents to a single daily meal cap.",
        evidence=[],
    )
    assert report.status == ConflictStatus.CONTRADICTION
    assert report.severity == ConflictSeverity.HIGH
