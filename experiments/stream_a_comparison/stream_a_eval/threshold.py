"""Validation-only threshold selection.

The search never receives test labels. Among cutoffs whose validation
false-sufficient rate is at most the pre-specified cap, it maximises
SUFFICIENT-class F1. Ties prefer a lower false-sufficient rate, then a
higher cutoff. If every cutoff exceeds the cap, the lowest false-sufficient
rate is selected instead of the cutoff with the highest F1.
"""

from __future__ import annotations

from typing import Any

from stream_a_eval.constants import FALSE_SUFFICIENT_RATE_CAP, THRESHOLD_GRID
from stream_a_eval.metrics import NEGATIVE, POSITIVE, classification_summary


def apply_threshold(score: float, threshold: float) -> str:
    if score >= threshold:
        return POSITIVE
    return NEGATIVE


def select_threshold(
    scores: list[float],
    labels: list[str],
    *,
    grid: list[float] | None = None,
    max_false_sufficient_rate: float = FALSE_SUFFICIENT_RATE_CAP,
) -> dict[str, Any]:
    """Choose a cutoff from validation scores and coverage labels only."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")
    if not scores:
        raise ValueError("Cannot select a threshold from an empty validation set.")

    candidates = grid if grid is not None else list(THRESHOLD_GRID)
    sweep: list[dict[str, Any]] = []
    for threshold in candidates:
        predictions = [apply_threshold(score, threshold) for score in scores]
        summary = classification_summary(labels, predictions, view="stop_continue")
        sweep.append(
            {
                "threshold": threshold,
                "sufficient_f1": summary["sufficient_f1"],
                "sufficient_recall": summary["sufficient_recall"],
                "macro_f1": summary["macro_f1"],
                "false_sufficient_rate": summary["false_sufficient_rate"] or 0.0,
            }
        )

    eligible = [
        row for row in sweep
        if row["false_sufficient_rate"] <= max_false_sufficient_rate
    ]
    if eligible:
        chosen = max(
            eligible,
            key=lambda row: (
                row["sufficient_f1"],
                -row["false_sufficient_rate"],
                row["macro_f1"],
                row["threshold"],
            ),
        )
        rule = (
            f"maximise validation SUFFICIENT F1 among thresholds with "
            f"false-sufficient rate <= {max_false_sufficient_rate}"
        )
    else:
        chosen = min(
            sweep,
            key=lambda row: (
                row["false_sufficient_rate"],
                -row["sufficient_f1"],
                -row["threshold"],
            ),
        )
        rule = (
            "no threshold met the false-sufficient cap; "
            "selected the minimum validation false-sufficient rate"
        )

    return {
        "threshold": chosen["threshold"],
        "selection_rule": rule,
        "max_false_sufficient_rate": max_false_sufficient_rate,
        "validation_sufficient_f1": chosen["sufficient_f1"],
        "validation_false_sufficient_rate": chosen["false_sufficient_rate"],
        "sweep": sweep,
        "n_validation_examples": len(scores),
        "positive_label": POSITIVE,
        "negative_label": NEGATIVE,
    }
