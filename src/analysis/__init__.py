"""Claim extraction, topic clustering, contradiction detection, and Q&A."""

from src.analysis.claim_extractor import StructuredLLM, extract_claims_corpus, extract_claims_from_chunk
from src.analysis.clustering import (
    cluster_claims_by_topic,
    filter_cross_document_clusters,
    normalize_topic,
)
from src.analysis.conflict_detector import (
    analyze_topic_cluster,
    build_executive_brief,
    detect_conflicts,
)
from src.analysis.qa_engine import PolicyQAEngine
from src.analysis.verifier import verify_claims, verify_verbatim_quote

__all__ = [
    "PolicyQAEngine",
    "StructuredLLM",
    "analyze_topic_cluster",
    "build_executive_brief",
    "cluster_claims_by_topic",
    "detect_conflicts",
    "extract_claims_corpus",
    "extract_claims_from_chunk",
    "filter_cross_document_clusters",
    "normalize_topic",
    "verify_claims",
    "verify_verbatim_quote",
]
