"""Topic normalization and cross-document clustering to avoid O(N^2) LLM comparisons."""

from __future__ import annotations

import re
from collections import defaultdict

from src.schemas import PolicyClaim

_NON_ALNUM_RE = re.compile(r"[^a-z0-9_]+")
_MULTI_UNDERSCORE_RE = re.compile(r"_+")


def normalize_topic(topic: str) -> str:
    """Canonicalize a topic string to clean snake_case."""
    cleaned = topic.strip().lower().replace("-", "_").replace(" ", "_")
    cleaned = _NON_ALNUM_RE.sub("_", cleaned)
    cleaned = _MULTI_UNDERSCORE_RE.sub("_", cleaned).strip("_")
    return cleaned or "general_policy"


def _topic_tokens(norm_topic: str) -> set[str]:
    stop = {"policy", "rule", "rules", "requirement", "requirements", "and", "of", "the"}
    tokens = {tok for tok in norm_topic.split("_") if tok and tok not in stop}
    return tokens or set(norm_topic.split("_"))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def cluster_claims_by_topic(
    claims: list[PolicyClaim],
    jaccard_merge_threshold: float = 0.6,
) -> dict[str, list[PolicyClaim]]:
    """Group claims by normalized topic, merging near-identical reordered topic tags."""
    raw_groups: dict[str, list[PolicyClaim]] = defaultdict(list)
    for claim in claims:
        raw_groups[normalize_topic(claim.topic)].append(claim)

    canonical_topics: list[str] = []
    merged: dict[str, list[PolicyClaim]] = defaultdict(list)

    for topic in sorted(raw_groups.keys()):
        tokens = _topic_tokens(topic)
        best_target: str | None = None
        best_sim = 0.0

        for existing in canonical_topics:
            sim = _jaccard(tokens, _topic_tokens(existing))
            if sim >= jaccard_merge_threshold and sim > best_sim:
                best_target = existing
                best_sim = sim

        target = best_target or topic
        if best_target is None:
            canonical_topics.append(topic)
        merged[target].extend(raw_groups[topic])

    return dict(merged)


def filter_cross_document_clusters(
    clusters: dict[str, list[PolicyClaim]],
) -> dict[str, list[PolicyClaim]]:
    """Retain only topic clusters containing claims from at least two distinct documents."""
    return {
        topic: group
        for topic, group in clusters.items()
        if len({c.doc_id for c in group}) >= 2
    }
