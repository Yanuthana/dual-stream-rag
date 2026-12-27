"""State-level and sequential trajectory evaluation for stopping controllers.

Thresholds are selected from sequential stopping outcomes on validation
trajectories. Gold labels are used only after a stopping decision is simulated.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.controller_dataset import trajectory_records


OUTCOME_PREMATURE = "premature_stop"
OUTCOME_CORRECT = "correct_stop"
OUTCOME_EXHAUSTED_INSUFFICIENT = "budget_exhausted_insufficient"
OUTCOME_EXHAUSTED_SUFFICIENT = "budget_exhausted_sufficient"
OUTCOME_ENV_INSUFFICIENT = "environment_exhausted_insufficient"
OUTCOME_ENV_SUFFICIENT = "environment_exhausted_sufficient"


def threshold_grid(start: float, stop: float, step: float) -> list[float]:
    values = []
    current = start
    while current <= stop + 1e-12:
        values.append(round(current, 10))
        current += step
    return values


def refine_thresholds(center: float, radius: float, step: float) -> list[float]:
    values = []
    current = max(0.01, center - radius)
    end = min(0.99, center + radius)
    while current <= end + 1e-12:
        values.append(round(current, 10))
        current += step
    return values


def state_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "n_states": int(len(y_true)),
        "threshold": float(threshold),
        "precision_stop": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_stop": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_stop": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_continue": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_continue": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_continue": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "confusion_matrix": {
            "tn_continue": int(tn),
            "fp_premature_state_stop": int(fp),
            "fn_missed_state_stop": int(fn),
            "tp_state_stop": int(tp),
        },
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    metrics["calibration_bins"] = calibration_bins(y_true, y_prob)
    return metrics


def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float]]:
    bins = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for index in range(n_bins):
        left, right = edges[index], edges[index + 1]
        if index == n_bins - 1:
            mask = (y_prob >= left) & (y_prob <= right)
        else:
            mask = (y_prob >= left) & (y_prob < right)
        if not np.any(mask):
            continue
        bins.append(
            {
                "bin_left": float(left),
                "bin_right": float(right),
                "n": int(mask.sum()),
                "mean_probability": float(y_prob[mask].mean()),
                "empirical_stop_rate": float(y_true[mask].mean()),
            }
        )
    return bins


def replay_one_trajectory(
    steps: list[dict[str, Any]],
    probabilities: list[float],
    threshold: float,
    max_loops: int,
) -> dict[str, Any]:
    if len(steps) != len(probabilities):
        raise ValueError("Each retrieval state must have one STOP probability.")
    if not steps:
        raise ValueError("Cannot replay an empty trajectory.")

    stop_index = None
    for index, probability in enumerate(probabilities):
        if probability >= threshold:
            stop_index = index
            break

    last_index = len(steps) - 1
    issued_stop = stop_index is not None
    chosen_index = stop_index if issued_stop else last_index
    chosen = steps[chosen_index]
    sufficient_at_stop = bool(chosen["evidence_sufficient"])
    first_sufficient = None
    for step in steps:
        if step["evidence_sufficient"]:
            first_sufficient = int(step["step"])
            break
    never_sufficient = first_sufficient is None
    executed_steps = int(chosen["step"]) + 1
    reached_budget = (not issued_stop) and (len(steps) >= max_loops or int(steps[-1]["step"]) + 1 >= max_loops)
    environment_exhausted = (not issued_stop) and not reached_budget

    if issued_stop and not sufficient_at_stop:
        outcome = OUTCOME_PREMATURE
    elif issued_stop and sufficient_at_stop:
        outcome = OUTCOME_CORRECT
    elif reached_budget and not sufficient_at_stop:
        outcome = OUTCOME_EXHAUSTED_INSUFFICIENT
    elif reached_budget and sufficient_at_stop:
        outcome = OUTCOME_EXHAUSTED_SUFFICIENT
    elif not sufficient_at_stop:
        outcome = OUTCOME_ENV_INSUFFICIENT
    else:
        outcome = OUTCOME_ENV_SUFFICIENT

    extra_steps = None
    missed_opportunity = False
    if first_sufficient is not None:
        extra_steps = max(0, int(chosen["step"]) - first_sufficient)
        if int(chosen["step"]) > first_sufficient:
            missed_opportunity = True
        if (not issued_stop) and sufficient_at_stop:
            missed_opportunity = True

    return {
        "stopping_step": int(chosen["step"]),
        "executed_steps": executed_steps,
        "issued_stop": issued_stop,
        "evidence_sufficient_at_stop": sufficient_at_stop,
        "coverage_at_stop": float(chosen["coverage_ratio"]),
        "first_sufficient_step": first_sufficient,
        "never_sufficient": never_sufficient,
        "extra_steps": extra_steps,
        "missed_stopping_opportunity": missed_opportunity,
        "budget_exhausted": (not issued_stop) and reached_budget,
        "environment_exhausted": environment_exhausted,
        "outcome": outcome,
        "premature_stop": outcome == OUTCOME_PREMATURE,
        "correct_stop": outcome == OUTCOME_CORRECT,
        "stop_probability_at_termination": float(probabilities[chosen_index]),
    }


def replay_frame(
    frame,
    probabilities: np.ndarray,
    threshold: float,
    max_loops: int,
) -> list[dict[str, Any]]:
    if len(frame) != len(probabilities):
        raise ValueError("Probability vector length must match the evaluation frame.")
    work = frame.copy()
    work = work.reset_index(drop=True)
    prob = np.asarray(probabilities, dtype=float)
    results = []
    records = trajectory_records(work)
    # trajectory_records uses original indices after reset, so they match positions.
    offset_lookup = {index: position for position, index in enumerate(work.index)}
    for record in records:
        positions = [offset_lookup[index] for index in record["indices"]]
        steps = []
        traj_probs = []
        for position in positions:
            row = work.iloc[position]
            steps.append(
                {
                    "step": int(row["step"]),
                    "evidence_sufficient": bool(row["evidence_sufficient"]),
                    "coverage_ratio": float(row["coverage_ratio"]),
                }
            )
            traj_probs.append(float(prob[position]))
        replay = replay_one_trajectory(steps, traj_probs, threshold, max_loops)
        replay["question_id"] = record["question_id"]
        replay["condition"] = record["condition"]
        replay["n_available_steps"] = record["n_steps"]
        results.append(replay)
    return results


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def aggregate_trajectory_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n_trajectories": 0}
    n_premature = sum(1 for row in results if row["premature_stop"])
    n_correct = sum(1 for row in results if row["correct_stop"])
    n_sufficient_end = sum(1 for row in results if row["evidence_sufficient_at_stop"])
    n_budget = sum(1 for row in results if row["budget_exhausted"])
    n_budget_insufficient = sum(
        1 for row in results if row["outcome"] == OUTCOME_EXHAUSTED_INSUFFICIENT
    )
    n_budget_sufficient = sum(
        1 for row in results if row["outcome"] == OUTCOME_EXHAUSTED_SUFFICIENT
    )
    n_env_insufficient = sum(
        1 for row in results if row["outcome"] == OUTCOME_ENV_INSUFFICIENT
    )
    n_never = sum(1 for row in results if row["never_sufficient"])
    n_missed = sum(1 for row in results if row["missed_stopping_opportunity"])
    extra_vals = [row["extra_steps"] for row in results if row["extra_steps"] is not None]
    oracle_steps = [
        row["first_sufficient_step"] + 1
        for row in results
        if row["first_sufficient_step"] is not None
    ]
    executed = [row["executed_steps"] for row in results]
    outcomes = defaultdict(int)
    for row in results:
        outcomes[row["outcome"]] += 1
    return {
        "n_trajectories": n,
        "n_questions": len({row["question_id"] for row in results}),
        "premature_stop_rate": n_premature / n,
        "premature_stop_n": n_premature,
        "premature_stop_denominator": n,
        "premature_stop_definition": (
            "Controller issued STOP at a state whose supporting-fact coverage was incomplete. "
            "Denominator is all evaluated trajectories."
        ),
        "correct_stop_rate": n_correct / n,
        "correct_stop_n": n_correct,
        "correct_stop_denominator": n,
        "correct_stop_definition": (
            "Controller issued STOP at a state with complete supporting-fact coverage."
        ),
        "evidence_sufficiency_at_termination": n_sufficient_end / n,
        "avg_retrieval_steps": float(np.mean(executed)),
        "avg_extra_steps_when_sufficient_reached": _mean(extra_vals),
        "extra_steps_denominator": len(extra_vals),
        "missed_stopping_opportunity_rate": n_missed / n,
        "budget_exhaustion_rate": n_budget / n,
        "budget_exhaustion_insufficient_rate": n_budget_insufficient / n,
        "budget_exhaustion_sufficient_rate": n_budget_sufficient / n,
        "environment_exhaustion_insufficient_rate": n_env_insufficient / n,
        "never_sufficient_rate": n_never / n,
        "never_sufficient_n": n_never,
        "mean_oracle_steps_when_reachable": _mean(oracle_steps),
        "oracle_denominator": len(oracle_steps),
        "mean_coverage_at_stop": float(np.mean([row["coverage_at_stop"] for row in results])),
        "outcomes": dict(outcomes),
        "fixed_budget_steps": float(np.mean([row["n_available_steps"] for row in results])),
    }


def evaluate_by_condition(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in results:
        grouped[row["condition"]].append(row)
    return {
        "aggregate": aggregate_trajectory_metrics(results),
        "by_condition": {
            condition: aggregate_trajectory_metrics(rows)
            for condition, rows in grouped.items()
        },
    }


def sequential_metrics_for_threshold(
    frame,
    probabilities: np.ndarray,
    threshold: float,
    max_loops: int,
) -> dict[str, Any]:
    results = replay_frame(frame, probabilities, threshold, max_loops)
    summary = evaluate_by_condition(results)
    summary["threshold"] = float(threshold)
    return summary


def select_threshold(
    frame,
    probabilities: np.ndarray,
    thresholds: Iterable[float],
    *,
    max_premature_stop_rate: float,
    max_loops: int,
) -> dict[str, Any]:
    sweep = []
    for threshold in thresholds:
        metrics = sequential_metrics_for_threshold(
            frame, probabilities, float(threshold), max_loops
        )
        aggregate = metrics["aggregate"]
        sweep.append(
            {
                "threshold": float(threshold),
                "premature_stop_rate": aggregate["premature_stop_rate"],
                "correct_stop_rate": aggregate["correct_stop_rate"],
                "avg_retrieval_steps": aggregate["avg_retrieval_steps"],
                "evidence_sufficiency_at_termination": aggregate[
                    "evidence_sufficiency_at_termination"
                ],
                "budget_exhaustion_rate": aggregate["budget_exhaustion_rate"],
                "avg_extra_steps_when_sufficient_reached": aggregate[
                    "avg_extra_steps_when_sufficient_reached"
                ],
                "qualifies": aggregate["premature_stop_rate"] <= max_premature_stop_rate,
            }
        )
    qualifying = [row for row in sweep if row["qualifies"]]
    if qualifying:
        chosen = min(
            qualifying,
            key=lambda row: (
                row["avg_retrieval_steps"],
                -row["evidence_sufficiency_at_termination"],
                -row["correct_stop_rate"],
                row["threshold"],
            ),
        )
        rule = "reliability_first_then_min_avg_steps"
        constraint_met = True
    else:
        chosen = min(
            sweep,
            key=lambda row: (
                row["premature_stop_rate"],
                row["avg_retrieval_steps"],
                -row["evidence_sufficiency_at_termination"],
            ),
        )
        rule = "lowest_premature_stop_then_min_avg_steps"
        constraint_met = False
    return {
        "selected_threshold": chosen["threshold"],
        "constraint_met": constraint_met,
        "max_premature_stop_rate": max_premature_stop_rate,
        "selection_rule": rule,
        "selected_metrics": chosen,
        "sweep": sweep,
    }


def question_grouped_bootstrap_delta(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    metric: str,
    *,
    iterations: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    by_q_a = defaultdict(list)
    by_q_b = defaultdict(list)
    for row in results_a:
        by_q_a[row["question_id"]].append(row)
    for row in results_b:
        by_q_b[row["question_id"]].append(row)
    question_ids = sorted(set(by_q_a) & set(by_q_b))
    if not question_ids:
        raise ValueError("No overlapping questions for paired bootstrap.")

    def metric_value(rows: list[dict[str, Any]]) -> float:
        summary = aggregate_trajectory_metrics(rows)
        value = summary[metric]
        if value is None:
            return float("nan")
        return float(value)

    observed = metric_value(results_b) - metric_value(results_a)
    rng = np.random.RandomState(seed)
    deltas = []
    for _ in range(iterations):
        sampled = rng.choice(question_ids, size=len(question_ids), replace=True)
        rows_a = [item for qid in sampled for item in by_q_a[qid]]
        rows_b = [item for qid in sampled for item in by_q_b[qid]]
        deltas.append(metric_value(rows_b) - metric_value(rows_a))
    deltas_arr = np.asarray(deltas, dtype=float)
    return {
        "metric": metric,
        "delta_b_minus_a": observed,
        "ci95_low": float(np.nanpercentile(deltas_arr, 2.5)),
        "ci95_high": float(np.nanpercentile(deltas_arr, 97.5)),
        "iterations": iterations,
        "n_questions": len(question_ids),
        "note": "Positive delta means model B is higher than model A on this metric.",
    }


def oracle_and_budget_baselines(frame, max_loops: int) -> dict[str, Any]:
    records = trajectory_records(frame.reset_index(drop=True))
    budget_results = []
    oracle_results = []
    for record in records:
        last = record["steps"][-1]
        budget_results.append(
            {
                "question_id": record["question_id"],
                "condition": record["condition"],
                "executed_steps": record["n_steps"],
                "n_available_steps": record["n_steps"],
                "evidence_sufficient_at_stop": bool(last["evidence_sufficient"]),
                "coverage_at_stop": float(last["coverage_ratio"]),
                "first_sufficient_step": record["first_sufficient_step"],
                "never_sufficient": record["never_sufficient"],
                "extra_steps": (
                    None
                    if record["first_sufficient_step"] is None
                    else max(0, int(last["step"]) - record["first_sufficient_step"])
                ),
                "missed_stopping_opportunity": record["first_sufficient_step"] is not None,
                "budget_exhausted": record["n_steps"] >= max_loops
                or int(last["step"]) + 1 >= max_loops,
                "environment_exhausted": record["n_steps"] < max_loops,
                "premature_stop": False,
                "correct_stop": False,
                "outcome": (
                    OUTCOME_EXHAUSTED_SUFFICIENT
                    if last["evidence_sufficient"]
                    else OUTCOME_EXHAUSTED_INSUFFICIENT
                ),
            }
        )
        if record["never_sufficient"]:
            chosen = last
            extra = None
            premature = False
            correct = False
            issued = False
        else:
            chosen = next(
                step
                for step in record["steps"]
                if int(step["step"]) == record["first_sufficient_step"]
            )
            extra = 0
            premature = False
            correct = True
            issued = True
        oracle_results.append(
            {
                "question_id": record["question_id"],
                "condition": record["condition"],
                "executed_steps": int(chosen["step"]) + 1,
                "n_available_steps": record["n_steps"],
                "evidence_sufficient_at_stop": bool(chosen["evidence_sufficient"]),
                "coverage_at_stop": float(chosen["coverage_ratio"]),
                "first_sufficient_step": record["first_sufficient_step"],
                "never_sufficient": record["never_sufficient"],
                "extra_steps": extra,
                "missed_stopping_opportunity": False,
                "budget_exhausted": record["never_sufficient"]
                and (
                    record["n_steps"] >= max_loops
                    or int(last["step"]) + 1 >= max_loops
                ),
                "environment_exhausted": record["never_sufficient"]
                and record["n_steps"] < max_loops,
                "premature_stop": premature,
                "correct_stop": correct,
                "issued_stop": issued,
                "outcome": (
                    OUTCOME_CORRECT
                    if correct
                    else OUTCOME_EXHAUSTED_INSUFFICIENT
                ),
            }
        )
    return {
        "fixed_budget": evaluate_by_condition(budget_results),
        "earliest_sufficient_oracle": evaluate_by_condition(oracle_results),
        "oracle_note": (
            "The oracle stops at the first sufficient step when one exists. "
            "Never-sufficient trajectories continue to the last available step "
            "and are not assigned a fake sufficient stop."
        ),
    }
