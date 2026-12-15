"""Cross-document conflict classification and deterministic executive brief builder."""

from __future__ import annotations

from src.analysis.claim_extractor import StructuredLLM
from src.analysis.clustering import cluster_claims_by_topic, filter_cross_document_clusters
from src.analysis.prompts import CONFLICT_ANALYSIS_SYSTEM, build_conflict_analysis_prompt
from src.schemas import (
    ClaimEvidence,
    ConflictJudgmentDraft,
    ConflictReport,
    ConflictSeverity,
    ConflictStatus,
    DocumentMetadata,
    ExecutiveBrief,
    PolicyClaim,
)

_STATUS_ORDER = {
    ConflictStatus.CONTRADICTION: 0,
    ConflictStatus.AMBIGUOUS_OVERLAP: 1,
    ConflictStatus.TEMPORAL_UPDATE: 2,
    ConflictStatus.SCOPE_DIFFERENCE: 3,
    ConflictStatus.CONSENSUS: 4,
}

_SEVERITY_ORDER = {
    ConflictSeverity.HIGH: 0,
    ConflictSeverity.MEDIUM: 1,
    ConflictSeverity.LOW: 2,
    ConflictSeverity.NONE: 3,
}


def analyze_topic_cluster(
    topic: str,
    claims: list[PolicyClaim],
    llm_client: StructuredLLM,
    conflict_index: int = 1,
) -> ConflictReport:
    """Classify a single cross-document topic cluster via Gemini structured output."""
    prompt = build_conflict_analysis_prompt(topic, claims)
    judgment = llm_client.generate_structured(
        prompt=prompt,
        response_schema=ConflictJudgmentDraft,
        system_instruction=CONFLICT_ANALYSIS_SYSTEM,
        temperature=0.0,
    )

    evidence = [
        ClaimEvidence(
            claim_id=c.claim_id,
            doc_id=c.doc_id,
            filename=c.filename,
            page_or_section=c.page_or_section,
            subject_scope=c.subject_scope,
            effective_date=c.effective_date,
            rule_statement=c.rule_statement,
            verbatim_quote=c.verbatim_quote,
            quote_verified=c.quote_verified,
        )
        for c in claims
    ]

    return ConflictReport(
        **judgment.model_dump(),
        conflict_id=f"cnf_{conflict_index:03d}_{topic}",
        topic=topic,
        evidence=evidence,
    )


def detect_conflicts(
    claims: list[PolicyClaim],
    llm_client: StructuredLLM,
    jaccard_merge_threshold: float = 0.6,
) -> list[ConflictReport]:
    """Cluster claims by topic and evaluate all cross-document topic clusters."""
    clusters = cluster_claims_by_topic(
        claims, jaccard_merge_threshold=jaccard_merge_threshold
    )
    cross_doc = filter_cross_document_clusters(clusters)

    reports: list[ConflictReport] = []
    for idx, (topic, group) in enumerate(sorted(cross_doc.items()), start=1):
        reports.append(analyze_topic_cluster(topic, group, llm_client, conflict_index=idx))

    reports.sort(
        key=lambda r: (
            _STATUS_ORDER.get(r.status, 99),
            _SEVERITY_ORDER.get(r.severity, 99),
            r.topic,
        )
    )
    return reports


def build_executive_brief(
    docs: list[DocumentMetadata],
    claims: list[PolicyClaim],
    reports: list[ConflictReport],
) -> ExecutiveBrief:
    """Synthesize a corpus-wide ExecutiveBrief deterministically (zero LLM calls)."""
    consensus_points: list[str] = []
    critical_contradictions: list[str] = []
    temporal_updates: list[str] = []
    scope_variations: list[str] = []

    for rep in reports:
        involved_docs = ", ".join(sorted({ev.filename for ev in rep.evidence}))
        entry = f"[{rep.topic}] {rep.summary} (Sources: {involved_docs})"
        if rep.status in {ConflictStatus.CONTRADICTION, ConflictStatus.AMBIGUOUS_OVERLAP}:
            critical_contradictions.append(f"[{rep.status.value}/{rep.severity.value}] {entry}")
        elif rep.status == ConflictStatus.TEMPORAL_UPDATE:
            temporal_updates.append(entry)
        elif rep.status == ConflictStatus.SCOPE_DIFFERENCE:
            scope_variations.append(entry)
        elif rep.status == ConflictStatus.CONSENSUS:
            consensus_points.append(entry)

    # Identify single-document topics and unverified claims as governance gaps
    clusters = cluster_claims_by_topic(claims)
    single_doc_topics = sorted(
        topic for topic, group in clusters.items() if len({c.doc_id for c in group}) == 1
    )
    policy_gaps: list[str] = []
    if single_doc_topics:
        policy_gaps.append(
            "Single-source topics without cross-document corroboration: "
            + ", ".join(single_doc_topics)
        )

    unverified_count = sum(1 for c in claims if not c.quote_verified)
    if unverified_count > 0:
        policy_gaps.append(
            f"{unverified_count} extracted claim(s) failed verbatim quote verification and need manual review."
        )

    return ExecutiveBrief(
        total_documents=len(docs),
        total_claims=len(claims),
        consensus_points=consensus_points,
        critical_contradictions=critical_contradictions,
        temporal_updates=temporal_updates,
        scope_variations=scope_variations,
        policy_gaps=policy_gaps,
    )
