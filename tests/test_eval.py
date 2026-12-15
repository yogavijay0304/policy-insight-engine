"""Unit tests for the Phase 4 golden dataset, metrics, and evaluation runner."""

from src.eval import (
    CasePrediction,
    compute_eval_metrics,
    compute_exact_status_accuracy,
    evaluate_cases,
    format_eval_report,
    load_golden_cases,
)
from src.schemas import ConflictJudgmentDraft, ConflictSeverity, ConflictStatus


def test_golden_dataset_loads_and_covers_all_statuses() -> None:
    """Verify the 24-case golden benchmark loads and spans all 5 conflict classes."""
    cases = load_golden_cases()
    assert len(cases) == 24
    statuses = {c.expected_status for c in cases}
    assert statuses == set(ConflictStatus)


def test_compute_eval_metrics_math() -> None:
    """Verify Precision, Recall, F1, Scope FP Rate, and Citation Faithfulness math."""
    cases = load_golden_cases()[:4]
    # Force case[0] (CONTRADICTION) -> CONTRADICTION (TP)
    # Force case[1] (CONTRADICTION) -> CONSENSUS (FN)
    # Use case[7] (SCOPE_DIFFERENCE) -> CONTRADICTION (FP + Scope FP!)
    scope_case = next(c for c in load_golden_cases() if c.expected_status == ConflictStatus.SCOPE_DIFFERENCE)
    consensus_case = next(c for c in load_golden_cases() if c.expected_status == ConflictStatus.CONSENSUS)

    predictions = [
        CasePrediction(cases[0], ConflictStatus.CONTRADICTION, 10.0, [True, True]),
        CasePrediction(cases[1], ConflictStatus.CONSENSUS, 20.0, [True, False]),
        CasePrediction(scope_case, ConflictStatus.CONTRADICTION, 30.0, [True, True]),
        CasePrediction(consensus_case, ConflictStatus.CONSENSUS, 20.0, [True, True]),
    ]
    metrics = compute_eval_metrics(predictions)

    assert metrics.total_cases == 4
    assert metrics.contradiction_precision == 0.5
    assert metrics.contradiction_recall == 0.5
    assert metrics.contradiction_f1 == 0.5
    assert metrics.scope_false_positive_rate == 1.0
    assert metrics.citation_faithfulness_rate == 0.875
    assert metrics.avg_latency_ms == 20.0
    assert compute_exact_status_accuracy(predictions) == 0.5


def test_evaluate_cases_and_report_formatting() -> None:
    """Verify end-to-end eval runner with an offline judge and mismatch reporting."""
    cases = load_golden_cases()
    expected_by_topic = {c.topic: c.expected_status for c in cases}

    class _AlmostPerfectJudge:
        def generate_structured(
            self,
            prompt: str,
            response_schema: type,
            system_instruction: str = "",
            temperature: float = 0.0,
            use_cache: bool = True,
        ) -> ConflictJudgmentDraft:
            first_line = prompt.splitlines()[0]
            topic = first_line.replace("Topic Cluster:", "").strip()
            # Intentionally misclassify one scope trap to test mismatch logging
            if topic == "pto_accrual":
                status = ConflictStatus.CONTRADICTION
            else:
                status = expected_by_topic[topic]
            return ConflictJudgmentDraft(
                status=status,
                severity=ConflictSeverity.HIGH if status == ConflictStatus.CONTRADICTION else ConflictSeverity.NONE,
                summary=f"Evaluated {topic}",
                reasoning="Offline evaluation check.",
                recommended_resolution=None,
            )

    metrics, details = evaluate_cases(cases, _AlmostPerfectJudge())
    report_text = format_eval_report(metrics, details)

    assert metrics.total_cases == 24
    assert metrics.contradiction_recall == 1.0
    assert metrics.scope_false_positive_rate == 0.2  # 1 of 5 scope traps misclassified
    assert "Misclassified Cases (1):" in report_text
    assert "eval_08 [pto_accrual]" in report_text
