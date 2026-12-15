"""Metric calculations for contradiction detection, scope FP rate, and citation grounding."""

from __future__ import annotations

from dataclasses import dataclass

from src.schemas import ConflictStatus, EvalCase, EvalMetrics


@dataclass
class CasePrediction:
    """Single evaluated benchmark prediction."""

    case: EvalCase
    predicted_status: ConflictStatus
    latency_ms: float
    citations_verified: list[bool]


def compute_eval_metrics(predictions: list[CasePrediction]) -> EvalMetrics:
    """Compute Contradiction Precision/Recall/F1, Scope FP Rate, and Citation Faithfulness."""
    if not predictions:
        return EvalMetrics(
            total_cases=0,
            contradiction_precision=0.0,
            contradiction_recall=0.0,
            contradiction_f1=0.0,
            scope_false_positive_rate=0.0,
            citation_faithfulness_rate=0.0,
            avg_latency_ms=0.0,
        )

    tp = 0
    fp = 0
    fn = 0
    scope_total = 0
    scope_false_positives = 0
    citation_flags: list[bool] = []
    latencies: list[float] = []

    for pred in predictions:
        expected = pred.case.expected_status
        actual = pred.predicted_status

        if expected == ConflictStatus.CONTRADICTION and actual == ConflictStatus.CONTRADICTION:
            tp += 1
        elif expected != ConflictStatus.CONTRADICTION and actual == ConflictStatus.CONTRADICTION:
            fp += 1
        elif expected == ConflictStatus.CONTRADICTION and actual != ConflictStatus.CONTRADICTION:
            fn += 1

        if expected == ConflictStatus.SCOPE_DIFFERENCE:
            scope_total += 1
            if actual == ConflictStatus.CONTRADICTION:
                scope_false_positives += 1

        citation_flags.extend(pred.citations_verified)
        latencies.append(pred.latency_ms)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    scope_fp_rate = scope_false_positives / scope_total if scope_total > 0 else 0.0
    citation_rate = (
        sum(1 for ok in citation_flags if ok) / len(citation_flags)
        if citation_flags
        else 1.0
    )
    avg_latency = sum(latencies) / len(latencies)

    return EvalMetrics(
        total_cases=len(predictions),
        contradiction_precision=round(precision, 4),
        contradiction_recall=round(recall, 4),
        contradiction_f1=round(f1, 4),
        scope_false_positive_rate=round(scope_fp_rate, 4),
        citation_faithfulness_rate=round(citation_rate, 4),
        avg_latency_ms=round(avg_latency, 2),
    )


def compute_exact_status_accuracy(predictions: list[CasePrediction]) -> float:
    """Return 5-class exact-match accuracy across all evaluated cases."""
    if not predictions:
        return 0.0
    correct = sum(
        1 for p in predictions if p.predicted_status == p.case.expected_status
    )
    return round(correct / len(predictions), 4)
