"""Classification and latency metrics for Stream A outputs.

Ground truth is the supporting-fact coverage label (SUFFICIENT or
INSUFFICIENT). UNCERTAIN and invalid model outputs are not counted as
SUFFICIENT. False-sufficient rate is the share of truly insufficient states
predicted SUFFICIENT.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Callable

from stream_a_eval.constants import N_BOOTSTRAP, SEED


POSITIVE = "SUFFICIENT"
NEGATIVE = "INSUFFICIENT"


def coverage_name(evidence_sufficient: bool) -> str:
    """Map a supporting-fact coverage flag to the experiment label."""
    if evidence_sufficient:
        return POSITIVE
    return NEGATIVE


def false_sufficient_rate(y_true: list[str], y_pred: list[str]) -> float | None:
    """Insufficient states predicted SUFFICIENT, over all insufficient states."""
    insufficient = [pred for truth, pred in zip(y_true, y_pred) if truth == NEGATIVE]
    if not insufficient:
        return None
    false_sufficient = sum(1 for pred in insufficient if pred == POSITIVE)
    return false_sufficient / len(insufficient)


def class_prf(y_true: list[str], y_pred: list[str], label: str) -> dict[str, float]:
    """Precision, recall, and F1 for one class.

    A prediction equal to another class, UNCERTAIN, or INVALID is a false
    negative for ``label`` and is not a true positive. It is a false positive
    only when the model actually predicted ``label``.
    """
    tp = fp = fn = 0
    for truth, pred in zip(y_true, y_pred):
        if pred == label and truth == label:
            tp += 1
        elif pred == label and truth != label:
            fp += 1
        elif truth == label and pred != label:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def confusion_counts(y_true: list[str], y_pred: list[str]) -> dict[str, int]:
    """Counts keyed by ``true_label|predicted_label``."""
    counts: dict[str, int] = defaultdict(int)
    for truth, pred in zip(y_true, y_pred):
        counts[f"{truth}|{pred}"] += 1
    return dict(counts)


def stop_continue_label(label: str | None) -> str:
    """Map a model label onto the binary stopping view.

    Only SUFFICIENT is STOP. INSUFFICIENT, UNCERTAIN, invalid, and missing
    outputs are CONTINUE, which is stored here as INSUFFICIENT so the same
    class metrics apply. This does not rewrite the stored categorical label.
    """
    if label == POSITIVE:
        return POSITIVE
    return NEGATIVE


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def classification_summary(
    y_true: list[str],
    y_pred: list[str],
    *,
    view: str,
) -> dict[str, Any]:
    """Summarise one evaluation slice.

    ``view="stop_continue"`` collapses every non-SUFFICIENT prediction to
    INSUFFICIENT before scoring. ``view="categorical"`` keeps UNCERTAIN and
    INVALID as distinct wrong predictions.
    """
    if view == "stop_continue":
        scored_pred = [stop_continue_label(pred) for pred in y_pred]
    elif view == "categorical":
        scored_pred = [pred if pred is not None else "INVALID" for pred in y_pred]
    else:
        raise ValueError(f"Unknown view: {view}")

    sufficient = class_prf(y_true, scored_pred, POSITIVE)
    insufficient = class_prf(y_true, scored_pred, NEGATIVE)
    uncertain = sum(1 for pred in y_pred if pred == "UNCERTAIN")
    invalid = sum(1 for pred in y_pred if pred in {None, "INVALID"})
    return {
        "total_examples": len(y_true),
        "sufficient_examples": sum(1 for truth in y_true if truth == POSITIVE),
        "insufficient_examples": sum(1 for truth in y_true if truth == NEGATIVE),
        "sufficient_precision": sufficient["precision"],
        "sufficient_recall": sufficient["recall"],
        "sufficient_f1": sufficient["f1"],
        "insufficient_precision": insufficient["precision"],
        "insufficient_recall": insufficient["recall"],
        "insufficient_f1": insufficient["f1"],
        "macro_f1": (sufficient["f1"] + insufficient["f1"]) / 2.0,
        "false_sufficient_rate": false_sufficient_rate(y_true, scored_pred),
        "uncertain_count": uncertain,
        "invalid_count": invalid,
        "confusion": confusion_counts(y_true, scored_pred),
    }


def cluster_bootstrap(
    rows: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None],
    *,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, float | None]:
    """Question-level bootstrap percentile interval.

    Retrieval steps from the same question are resampled together.
    """
    if not rows:
        return {"low": None, "high": None, "n_bootstrap": n_bootstrap}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["question_id"]].append(row)
    question_ids = list(grouped)
    if len(question_ids) < 2:
        point = metric_fn(rows)
        return {"low": point, "high": point, "n_bootstrap": 0}

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_bootstrap):
        drawn: list[dict[str, Any]] = []
        for _ in question_ids:
            chosen = question_ids[rng.randrange(len(question_ids))]
            drawn.extend(grouped[chosen])
        value = metric_fn(drawn)
        if value is not None:
            samples.append(value)
    if not samples:
        return {"low": None, "high": None, "n_bootstrap": n_bootstrap}
    samples.sort()
    low_index = int(0.025 * (len(samples) - 1))
    high_index = int(0.975 * (len(samples) - 1))
    return {
        "low": samples[low_index],
        "high": samples[high_index],
        "n_bootstrap": len(samples),
    }


def rows_metric(rows: list[dict[str, Any]], field: str, view: str) -> float | None:
    """Compute one summary field from row dicts with truth and prediction keys."""
    if not rows:
        return None
    summary = classification_summary(
        [row["ground_truth_coverage_label"] for row in rows],
        [row["predicted_label"] for row in rows],
        view=view,
    )
    return summary[field]
