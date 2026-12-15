"""Evaluation runner and CLI scorecard for the Policy Insight Engine."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from src.analysis.claim_extractor import StructuredLLM
from src.analysis.conflict_detector import analyze_topic_cluster
from src.config import PROJECT_ROOT
from src.eval.metrics import (
    CasePrediction,
    compute_eval_metrics,
)
from src.llm_client import GeminiClient
from src.schemas import EvalCase, EvalMetrics

DEFAULT_GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "golden_cases.json"


def load_golden_cases(path: Path = DEFAULT_GOLDEN_PATH) -> list[EvalCase]:
    """Load and validate labeled EvalCase records from JSON."""
    raw = Path(path).read_text(encoding="utf-8")
    adapter = TypeAdapter(list[EvalCase])
    return adapter.validate_json(raw)


def evaluate_cases(
    cases: list[EvalCase],
    llm_client: StructuredLLM,
) -> tuple[EvalMetrics, list[dict[str, Any]]]:
    """Run conflict judgment on each golden case and compute benchmark metrics."""
    predictions: list[CasePrediction] = []
    details: list[dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        start = time.perf_counter()
        report = analyze_topic_cluster(
            topic=case.topic,
            claims=[case.claim_a, case.claim_b],
            llm_client=llm_client,
            conflict_index=idx,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        cit_flags = [ev.quote_verified for ev in report.evidence]

        predictions.append(
            CasePrediction(
                case=case,
                predicted_status=report.status,
                latency_ms=elapsed_ms,
                citations_verified=cit_flags,
            )
        )
        details.append(
            {
                "case_id": case.case_id,
                "topic": case.topic,
                "expected": case.expected_status.value,
                "predicted": report.status.value,
                "correct": report.status == case.expected_status,
                "severity": report.severity.value,
                "latency_ms": round(elapsed_ms, 2),
                "summary": report.summary,
            }
        )

    metrics = compute_eval_metrics(predictions)
    return metrics, details


def format_eval_report(metrics: EvalMetrics, details: list[dict[str, Any]]) -> str:
    """Format a clean scorecard and mismatch breakdown for terminal or UI display."""
    exact_acc = (
        round(sum(1 for d in details if d["correct"]) / len(details), 4)
        if details
        else 0.0
    )
    lines = [
        "=== Policy Contradiction Evaluation Scorecard ===",
        f"Total Cases                : {metrics.total_cases}",
        f"5-Class Exact Accuracy     : {exact_acc:.2%}",
        f"Contradiction Precision    : {metrics.contradiction_precision:.2%}",
        f"Contradiction Recall       : {metrics.contradiction_recall:.2%}",
        f"Contradiction F1           : {metrics.contradiction_f1:.2%}",
        f"Scope False-Positive Rate  : {metrics.scope_false_positive_rate:.2%}",
        f"Citation Faithfulness Rate : {metrics.citation_faithfulness_rate:.2%}",
        f"Avg Latency / Case (ms)    : {metrics.avg_latency_ms:.1f}",
    ]

    mismatches = [d for d in details if not d["correct"]]
    if mismatches:
        lines.append("")
        lines.append(f"Misclassified Cases ({len(mismatches)}):")
        for m in mismatches:
            lines.append(
                f"  - {m['case_id']} [{m['topic']}]: expected={m['expected']} "
                f"predicted={m['predicted']} | {m['summary']}"
            )
    else:
        lines.append("")
        lines.append("All cases matched expected classifications!")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Policy Insight Engine golden eval.")
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_GOLDEN_PATH,
        help="Path to golden_cases.json",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max cases to evaluate (useful on free-tier quota).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save detailed JSON report.",
    )
    args = parser.parse_args()

    cases = load_golden_cases(args.path)
    if args.limit > 0:
        cases = cases[: args.limit]

    client = GeminiClient()
    metrics, details = evaluate_cases(cases, client)
    print(format_eval_report(metrics, details))
    print(
        f"\nAPI Telemetry -> live_calls={client.metrics.live_generation_calls}, "
        f"cache_hits={client.metrics.cache_hits}, retries={client.metrics.retries}, "
        f"tokens_in={client.metrics.input_tokens}, tokens_out={client.metrics.output_tokens}"
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {"metrics": metrics.model_dump(), "details": details},
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
