"""evaluate.py — Compute all evaluation metrics for stopping controllers.

METRICS
-------
1. Premature Stopping Rate
   Fraction of decisions where controller stopped but evidence was NOT sufficient.
   Denominator: all questions evaluated (not only those that stopped early).

2. Average Retrieval Loops
   Mean n_loops across all evaluated questions.

3. Successful Stopping Rate
   Fraction of questions where the controller stopped AND evidence was sufficient.

4. Evidence Coverage at Stopping
   Mean fraction of annotated supporting facts present when the controller stops.

5. Unnecessary Retrieval Loops
   Mean number of loops beyond the earliest sufficient step.
   Computed only for questions where an earliest sufficient step exists.

6. Decision Classification Metrics
   Precision, Recall, F1 for STOP and CONTINUE classes.
   Uses step-level labels (not question-level), so same question can contribute
   multiple rows.

7. Computational Overhead
   Average feature extraction time and controller inference time per question.

8. Answer Accuracy
   NOT measured.  No answer generation stage is implemented.
   Explicitly stated in all outputs.

INTEGRITY RULES
---------------
- Results are computed on the TEST split only.
- Training and validation question IDs must be excluded.
- Ground-truth labels come from HotpotQA supporting facts (via labels.py).
- Gold annotations must NOT appear in model features.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    classification_report,
    precision_recall_fscore_support,
)


# ---------------------------------------------------------------------------
# Per-question result collection
# ---------------------------------------------------------------------------
def collect_results(
    trajectories: list[dict[str, Any]],
    question_ids: set[str],
    policy_fn,
    controller_name: str,
) -> list[dict[str, Any]]:
    """Apply a stopping policy to every question and collect results.

    Args:
        trajectories: Enriched trajectories (with stream_a, stream_b, label).
        question_ids: IDs to evaluate (test split).
        policy_fn: Callable(trajectory_dict) -> stopping_result_dict.
        controller_name: For labelling output rows.

    Returns:
        List of result dicts, one per question.
    """
    results = []
    for traj in trajectories:
        if traj["question_id"] not in question_ids:
            continue

        steps = traj["steps"]
        if not steps:
            continue

        t0 = time.time()
        result = policy_fn(steps)
        elapsed = time.time() - t0

        # Find earliest sufficient step from labels.
        earliest_sufficient = None
        for sd in steps:
            if sd.get("label", {}).get("evidence_sufficient", False):
                earliest_sufficient = sd["step"]
                break

        stopping_step = result["stopping_step"]
        stopping_label = result.get("stopping_label", {})
        evidence_sufficient_at_stop = stopping_label.get("evidence_sufficient", False)
        coverage_at_stop = stopping_label.get("coverage_fraction", 0.0)

        # Unnecessary loops: loops after evidence first became sufficient.
        if earliest_sufficient is not None:
            unnecessary = max(0, stopping_step - earliest_sufficient)
        else:
            unnecessary = None  # Evidence never sufficient in this trajectory.

        # Premature stop: stopped but evidence was not yet sufficient.
        is_premature = (stopping_step < steps[-1]["step"]) and not evidence_sufficient_at_stop

        results.append(
            {
                "question_id": traj["question_id"],
                "controller": controller_name,
                "stopping_step": stopping_step,
                "n_loops": result["n_loops"],
                "stopped_early": result["stopped_early"],
                "evidence_sufficient_at_stop": evidence_sufficient_at_stop,
                "coverage_at_stop": coverage_at_stop,
                "earliest_sufficient_step": earliest_sufficient,
                "unnecessary_loops": unnecessary,
                "is_premature_stop": is_premature,
                "inference_time_s": elapsed,
                "n_total_steps": len(steps),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Aggregate metrics computation
# ---------------------------------------------------------------------------
def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute all aggregate metrics from per-question results.

    Args:
        results: Output of collect_results().

    Returns:
        Dict of metric name → value.  All rates include denominators.
    """
    n = len(results)
    if n == 0:
        return {"error": "No results to evaluate."}

    n_premature = sum(1 for r in results if r["is_premature_stop"])
    n_successful_stop = sum(
        1 for r in results
        if r["stopped_early"] and r["evidence_sufficient_at_stop"]
    )
    avg_loops = float(np.mean([r["n_loops"] for r in results]))
    avg_coverage = float(np.mean([r["coverage_at_stop"] for r in results]))

    # Unnecessary loops (only where earliest sufficient step exists).
    unnecessary_vals = [
        r["unnecessary_loops"]
        for r in results
        if r["unnecessary_loops"] is not None
    ]
    avg_unnecessary = float(np.mean(unnecessary_vals)) if unnecessary_vals else None

    # Compute step-level classification metrics from the trajectory steps.
    # We use each step's ground-truth label and whether the controller would
    # have stopped at that step.  This is assembled in compute_step_metrics().

    return {
        "controller": results[0]["controller"] if results else "unknown",
        "n_questions": n,
        "premature_stops": {
            "n": n_premature,
            "rate": round(n_premature / n, 4),
            "denominator": n,
            "definition": "Stopped early but evidence was not sufficient at that step.",
        },
        "successful_stops": {
            "n": n_successful_stop,
            "rate": round(n_successful_stop / n, 4),
            "denominator": n,
            "definition": "Stopped early and evidence was sufficient at that step.",
        },
        "avg_retrieval_loops": round(avg_loops, 3),
        "avg_coverage_at_stop": round(avg_coverage, 4),
        "avg_unnecessary_loops": (
            round(avg_unnecessary, 3) if avg_unnecessary is not None else None
        ),
        "unnecessary_loops_denominator": len(unnecessary_vals),
        "answer_accuracy": "not_measured — no answer generation stage implemented.",
    }


def compute_step_metrics(
    trajectories: list[dict[str, Any]],
    question_ids: set[str],
    policy_fn,
) -> dict[str, Any]:
    """Compute step-level precision/recall/F1 for STOP and CONTINUE classes.

    At each step, the ground truth is 1 if evidence is sufficient (should stop),
    0 otherwise.  The prediction is 1 if the controller stops at or before
    this step.

    IMPORTANT: The step-level prediction is a simplification.  The controller
    fires once per question (at the chosen stopping step).  Steps before the
    stopping step are predicted CONTINUE, steps at or after are predicted STOP.

    Args:
        trajectories: Enriched trajectories.
        question_ids: Test split IDs.
        policy_fn: Callable(steps) -> result_dict.

    Returns:
        Classification metrics dict.
    """
    y_true = []
    y_pred = []

    for traj in trajectories:
        if traj["question_id"] not in question_ids:
            continue
        steps = traj["steps"]
        if not steps:
            continue

        result = policy_fn(steps)
        stopping_step = result["stopping_step"]

        for sd in steps:
            true_label = 1 if sd.get("label", {}).get("evidence_sufficient", False) else 0
            pred_label = 1 if sd["step"] >= stopping_step else 0
            y_true.append(true_label)
            y_pred.append(pred_label)

    if not y_true:
        return {"error": "No step-level labels available."}

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=[0, 1], zero_division=0
    )

    return {
        "n_steps": len(y_true),
        "class_distribution": {
            "CONTINUE_true": int((y_true_arr == 0).sum()),
            "STOP_true": int((y_true_arr == 1).sum()),
        },
        "CONTINUE": {
            "precision": round(float(prec[0]), 4),
            "recall": round(float(rec[0]), 4),
            "f1": round(float(f1[0]), 4),
        },
        "STOP": {
            "precision": round(float(prec[1]), 4),
            "recall": round(float(rec[1]), 4),
            "f1": round(float(f1[1]), 4),
        },
    }


# ---------------------------------------------------------------------------
# Full evaluation pipeline
# ---------------------------------------------------------------------------
def evaluate_controller(
    trajectories: list[dict[str, Any]],
    question_ids: set[str],
    policy_fn,
    controller_name: str,
    output_dir: str | Path,
    condition: str = "normal",
) -> dict[str, Any]:
    """Run full evaluation and save results.

    Args:
        trajectories: Enriched trajectory list.
        question_ids: Test split IDs.
        policy_fn: Callable(steps) -> result_dict.
        controller_name: Name for output files.
        output_dir: Where to save metrics JSON.
        condition: Retrieval condition name.

    Returns:
        Combined metrics dict.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_question = collect_results(
        trajectories, question_ids, policy_fn, controller_name
    )
    agg_metrics = compute_metrics(per_question)
    step_metrics = compute_step_metrics(trajectories, question_ids, policy_fn)

    combined = {
        "controller": controller_name,
        "condition": condition,
        "aggregate": agg_metrics,
        "step_classification": step_metrics,
        "per_question": per_question,
    }

    out_file = output_dir / f"{condition}_{controller_name}.json"
    with out_file.open("w") as fh:
        json.dump(combined, fh, indent=2)
    print(f"Metrics saved to {out_file}")

    _print_summary(agg_metrics, step_metrics, controller_name, condition)
    return combined


def _print_summary(
    agg: dict[str, Any],
    step: dict[str, Any],
    name: str,
    condition: str,
) -> None:
    print(f"\n{'='*60}")
    print(f"Controller: {name}   Condition: {condition}")
    print(f"{'='*60}")
    print(f"  Questions evaluated:   {agg.get('n_questions', '?')}")
    print(f"  Premature stop rate:   {agg.get('premature_stops', {}).get('rate', '?'):.3f}")
    print(f"  Successful stop rate:  {agg.get('successful_stops', {}).get('rate', '?'):.3f}")
    print(f"  Avg retrieval loops:   {agg.get('avg_retrieval_loops', '?')}")
    print(f"  Avg coverage at stop:  {agg.get('avg_coverage_at_stop', '?'):.3f}")
    print(f"  Avg unnecessary loops: {agg.get('avg_unnecessary_loops', 'N/A')}")
    if "STOP" in step:
        print(f"  STOP  F1:              {step['STOP']['f1']:.3f}")
        print(f"  CONTINUE F1:           {step['CONTINUE']['f1']:.3f}")
    print(f"  Answer accuracy:       not measured")


# ---------------------------------------------------------------------------
# Comparison table (all controllers, one condition)
# ---------------------------------------------------------------------------
def build_comparison_table(
    all_metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assemble a flat comparison table from a list of metric dicts.

    Args:
        all_metrics: List of combined metric dicts from evaluate_controller().

    Returns:
        List of row dicts suitable for pandas DataFrame or CSV export.
    """
    rows = []
    for m in all_metrics:
        agg = m.get("aggregate", {})
        step = m.get("step_classification", {})
        rows.append(
            {
                "controller": m.get("controller"),
                "condition": m.get("condition"),
                "n_questions": agg.get("n_questions"),
                "premature_stop_rate": agg.get("premature_stops", {}).get("rate"),
                "successful_stop_rate": agg.get("successful_stops", {}).get("rate"),
                "avg_retrieval_loops": agg.get("avg_retrieval_loops"),
                "avg_coverage_at_stop": agg.get("avg_coverage_at_stop"),
                "avg_unnecessary_loops": agg.get("avg_unnecessary_loops"),
                "stop_f1": step.get("STOP", {}).get("f1"),
                "stop_precision": step.get("STOP", {}).get("precision"),
                "stop_recall": step.get("STOP", {}).get("recall"),
                "continue_f1": step.get("CONTINUE", {}).get("f1"),
            }
        )
    return rows
