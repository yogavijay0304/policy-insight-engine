"""Golden conflict benchmark and faithfulness evaluation."""

from src.eval.metrics import (
    CasePrediction,
    compute_eval_metrics,
    compute_exact_status_accuracy,
)
from src.eval.run_eval import (
    DEFAULT_GOLDEN_PATH,
    evaluate_cases,
    format_eval_report,
    load_golden_cases,
)

__all__ = [
    "CasePrediction",
    "DEFAULT_GOLDEN_PATH",
    "compute_eval_metrics",
    "compute_exact_status_accuracy",
    "evaluate_cases",
    "format_eval_report",
    "load_golden_cases",
]
