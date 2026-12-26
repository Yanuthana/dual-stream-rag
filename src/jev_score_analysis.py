"""Offline Stream A JEV score analysis.

Ground-truth labels are joined only here. Thresholds stay frozen. This module
does not train a controller or change retrieval.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.development_trajectories import load_jsonl, resolve_path, write_json
from src.jev_score_generation import (
    CONDITIONS,
    SPLITS,
    load_label_index,
    output_root,
    score_paths,
    trajectory_paths,
)

ROOT = Path(__file__).resolve().parents[1]


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return num / den


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
        }
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "p10": percentile(values, 10),
        "p25": percentile(values, 25),
        "p75": percentile(values, 75),
        "p90": percentile(values, 90),
    }


def overlap_coefficient(pos: list[float], neg: list[float], bins: int = 20) -> float | None:
    if not pos or not neg:
        return None
    hist_pos, edges = np.histogram(pos, bins=bins, range=(0.0, 1.0), density=True)
    hist_neg, _ = np.histogram(neg, bins=bins, range=(0.0, 1.0), density=True)
    width = edges[1] - edges[0]
    return float(np.minimum(hist_pos, hist_neg).sum() * width)


def classification_metrics(y_true: list[int], scores: list[float], threshold: float) -> dict[str, Any]:
    y_pred = [1 if score >= threshold else 0 for score in scores]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auroc = None
    auprc = None
    if len(set(y_true)) == 2:
        auroc = float(roc_auc_score(y_true, scores))
        auprc = float(average_precision_score(y_true, scores))
    return {
        "n": len(y_true),
        "threshold": threshold,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "auroc": auroc,
        "auprc": auprc,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "positive_definition": "ground-truth sufficient / predicted STOP",
    }


def threshold_independent_metrics(y_true: list[int], scores: list[float]) -> dict[str, Any]:
    auroc = None
    auprc = None
    if len(set(y_true)) == 2:
        auroc = float(roc_auc_score(y_true, scores))
        auprc = float(average_precision_score(y_true, scores))
    return {"n": len(y_true), "auroc": auroc, "auprc": auprc}


def load_joined_rows(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for split in SPLITS:
        for condition in CONDITIONS:
            labels = load_label_index(cfg, split, condition)
            trajectories = {
                row["question_id"]: row
                for row in load_jsonl(trajectory_paths(cfg, split, condition)["trajectories"])
            }
            scores = load_jsonl(score_paths(cfg, split, condition)["scores"])
            latest = {}
            for record in scores:
                latest[record["state_id"]] = record
            for record in latest.values():
                if record.get("status") != "success":
                    continue
                label_row = labels[record["question_id"]]
                step_label = next(
                    item for item in label_row["step_labels"] if int(item["step"]) == int(record["step"])
                )
                traj = trajectories[record["question_id"]]
                step = next(
                    item for item in traj["runtime"]["steps"] if int(item["step"]) == int(record["step"])
                )
                rows.append(
                    {
                        "state_id": record["state_id"],
                        "question_id": record["question_id"],
                        "split": split,
                        "condition": condition,
                        "step": int(record["step"]),
                        "question_type": traj["runtime"].get("question_type", "unknown"),
                        "question": traj["runtime"]["question"],
                        "score": float(record["interpreted_score"]),
                        "sufficient": bool(step_label["evidence_sufficient"]),
                        "coverage_ratio": step_label.get("coverage_ratio"),
                        "missing_supporting_facts": step_label.get("missing_facts")
                        or step_label.get("missing_supporting_facts"),
                        "n_accumulated_sentences": record.get("n_accumulated_sentences"),
                        "selected_sentence_ids": record.get("selected_sentence_ids"),
                        "paragraphs": step["accumulated_evidence"],
                        "accumulated_sentence_ids": step["accumulated_sentence_ids"],
                        "first_sufficient_step": label_row.get("first_sufficient_step"),
                        "budget_exhausted": label_row.get("budget_exhausted"),
                        "environment_exhausted": label_row.get("environment_exhausted"),
                        "termination_reason": traj["runtime"].get("termination_reason"),
                        "n_steps": traj["runtime"]["n_steps"],
                    }
                )
    return rows


def sequential_diagnostics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    by_traj: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_traj[(row["split"], row["condition"], row["question_id"])].append(row)

    n = 0
    predicted_stop = 0
    premature = 0
    stopped_sufficient = 0
    budget_exhaustion = 0
    environment_exhaustion = 0
    budget_insufficient = 0
    stop_steps = []
    unnecessary = []
    for key, steps in by_traj.items():
        steps = sorted(steps, key=lambda item: item["step"])
        n += 1
        stop_at = None
        for step in steps:
            if step["score"] >= threshold:
                stop_at = step
                break
        last = steps[-1]
        if stop_at is not None:
            predicted_stop += 1
            stop_steps.append(stop_at["step"] + 1)
            if stop_at["sufficient"]:
                stopped_sufficient += 1
                first = stop_at["first_sufficient_step"]
                if first is not None:
                    unnecessary.append(max(0, stop_at["step"] - int(first)))
            else:
                premature += 1
        else:
            stop_steps.append(last["step"] + 1)
            if last.get("environment_exhausted") or last.get("termination_reason") == "environment_exhausted":
                environment_exhaustion += 1
            else:
                budget_exhaustion += 1
            if not last["sufficient"]:
                budget_insufficient += 1

    return {
        "threshold": threshold,
        "n_trajectories": n,
        "denominators": {
            "premature_stopping_rate": "trajectories whose first predicted STOP occurs on an insufficient state / all trajectories",
            "stopped_with_sufficient_evidence": "trajectories whose first predicted STOP occurs on a sufficient state / all trajectories",
            "predicted_stop": "trajectories with any score >= threshold / all trajectories",
            "budget_exhaustion": "trajectories with no predicted STOP and retrieval budget exhausted / all trajectories",
            "environment_exhaustion": "trajectories with no predicted STOP and corpus exhausted / all trajectories",
            "budget_exhausted_insufficient": "trajectories that never predicted STOP and ended insufficient / all trajectories",
            "unnecessary_steps": "mean extra retrieval steps after first sufficiency among trajectories that stopped on a sufficient state and had a recorded first sufficient step",
        },
        "predicted_stop_n": predicted_stop,
        "predicted_stop_rate": _safe_div(predicted_stop, n),
        "premature_stop_n": premature,
        "premature_stopping_rate": _safe_div(premature, n),
        "stopped_sufficient_n": stopped_sufficient,
        "stopped_sufficient_rate": _safe_div(stopped_sufficient, n),
        "budget_exhaustion_n": budget_exhaustion,
        "budget_exhaustion_rate": _safe_div(budget_exhaustion, n),
        "environment_exhaustion_n": environment_exhaustion,
        "environment_exhaustion_rate": _safe_div(environment_exhaustion, n),
        "ended_insufficient_without_stop_n": budget_insufficient,
        "ended_insufficient_without_stop_rate": _safe_div(budget_insufficient, n),
        "average_stopping_step_1indexed": float(np.mean(stop_steps)) if stop_steps else None,
        "average_unnecessary_steps_after_sufficiency": float(np.mean(unnecessary)) if unnecessary else None,
        "n_unnecessary_measured": len(unnecessary),
    }


def grouped_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    y_true = [1 if row["sufficient"] else 0 for row in rows]
    scores = [row["score"] for row in rows]
    pos = [row["score"] for row in rows if row["sufficient"]]
    neg = [row["score"] for row in rows if not row["sufficient"]]
    return {
        "n_states": len(rows),
        "n_sufficient": len(pos),
        "n_insufficient": len(neg),
        "score_all": distribution(scores),
        "score_sufficient": distribution(pos),
        "score_insufficient": distribution(neg),
        "overlap_coefficient": overlap_coefficient(pos, neg),
        "threshold_metrics": classification_metrics(y_true, scores, threshold) if rows else None,
        "threshold_independent": threshold_independent_metrics(y_true, scores) if rows else None,
    }


def paired_condition_deltas(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    by_key = {}
    for row in rows:
        by_key[(row["split"], row["question_id"], row["condition"], row["step"])] = row
    results = {}
    for split in SPLITS:
        qids = sorted({row["question_id"] for row in rows if row["split"] == split})
        for other in ("distractor", "ranking_degraded"):
            score_deltas = []
            auroc_ready_normal = []
            for qid in qids:
                normal_steps = [
                    row for row in rows
                    if row["split"] == split and row["question_id"] == qid and row["condition"] == "normal"
                ]
                other_steps = [
                    row for row in rows
                    if row["split"] == split and row["question_id"] == qid and row["condition"] == other
                ]
                if not normal_steps or not other_steps:
                    continue
                normal_final = max(normal_steps, key=lambda item: item["step"])
                other_final = max(other_steps, key=lambda item: item["step"])
                score_deltas.append(other_final["score"] - normal_final["score"])
            results[f"{split}:{other}_minus_normal_final_score"] = distribution(score_deltas)
    return results


def find_failure_cases(rows: list[dict[str, Any]], high: float, low: float) -> dict[str, list[dict[str, Any]]]:
    high_insufficient = [
        row for row in rows if (not row["sufficient"]) and row["score"] >= high
    ]
    low_sufficient = [
        row for row in rows if row["sufficient"] and row["score"] <= low
    ]
    high_insufficient.sort(key=lambda item: item["score"], reverse=True)
    low_sufficient.sort(key=lambda item: item["score"])

    by_traj: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_traj[(row["split"], row["condition"], row["question_id"])].append(row)

    score_up_without_support = []
    high_while_stagnant = []
    incomplete_multihop = []
    distractor_inflation = []
    fluctuations = []

    for (split, condition, qid), steps in by_traj.items():
        steps = sorted(steps, key=lambda item: item["step"])
        for prev, curr in zip(steps, steps[1:]):
            support_gain = (curr.get("coverage_ratio") or 0) - (prev.get("coverage_ratio") or 0)
            delta = curr["score"] - prev["score"]
            if support_gain <= 0 and delta >= 0.15:
                score_up_without_support.append(_case(curr, prev, "score_increase_without_new_support"))
            if curr["score"] >= high and support_gain <= 0 and not curr["sufficient"]:
                high_while_stagnant.append(_case(curr, prev, "high_score_while_coverage_stagnant"))
            if abs(delta) >= 0.25:
                fluctuations.append(_case(curr, prev, "large_consecutive_score_change"))
        last = steps[-1]
        if (not last["sufficient"]) and last["score"] >= high and (last.get("coverage_ratio") or 0) > 0:
            incomplete_multihop.append(_case(last, None, "incomplete_multihop_high_score"))
        if condition == "distractor":
            normal_match = [
                row for row in rows
                if row["split"] == split
                and row["question_id"] == qid
                and row["condition"] == "normal"
                and row["step"] == last["step"]
            ]
            if normal_match and last["score"] - normal_match[0]["score"] >= 0.20 and not last["sufficient"]:
                distractor_inflation.append(_case(last, normal_match[0], "distractor_score_inflation"))

    def take(items: list[dict[str, Any]], n: int = 8) -> list[dict[str, Any]]:
        return items[:n]

    return {
        "high_score_insufficient": take([_case(row, None, "high_score_insufficient") for row in high_insufficient]),
        "low_score_sufficient": take([_case(row, None, "low_score_sufficient") for row in low_sufficient]),
        "score_increase_without_new_support": take(score_up_without_support),
        "high_score_while_coverage_stagnant": take(high_while_stagnant),
        "incomplete_multihop": take(incomplete_multihop),
        "distractor_inflation": take(distractor_inflation),
        "score_fluctuations": take(fluctuations),
        "counts": {
            "high_score_insufficient": len(high_insufficient),
            "low_score_sufficient": len(low_sufficient),
            "score_increase_without_new_support": len(score_up_without_support),
            "high_score_while_coverage_stagnant": len(high_while_stagnant),
            "incomplete_multihop": len(incomplete_multihop),
            "distractor_inflation": len(distractor_inflation),
            "score_fluctuations": len(fluctuations),
        },
    }


def _case(row: dict[str, Any], previous: dict[str, Any] | None, pattern: str) -> dict[str, Any]:
    missing = row.get("missing_supporting_facts") or []
    retrieved_ids = set(row.get("accumulated_sentence_ids") or [])
    selected_ids = set(row.get("selected_sentence_ids") or [])
    if missing and not row["sufficient"]:
        diagnosis = "retrieval_or_ground_truth"
        if retrieved_ids and selected_ids != retrieved_ids:
            diagnosis = "input_preparation"
        elif row["sufficient"] is False and not missing:
            diagnosis = "ground_truth_limitation"
        else:
            diagnosis = "retrieval_failure_or_verification"
    elif row["sufficient"] and selected_ids != retrieved_ids:
        diagnosis = "input_preparation"
    elif row["sufficient"]:
        diagnosis = "verification_failure"
    else:
        diagnosis = "verification_or_retrieval"
    payload = {
        "pattern": pattern,
        "question_id": row["question_id"],
        "split": row["split"],
        "condition": row["condition"],
        "step": row["step"],
        "question": row["question"],
        "question_type": row["question_type"],
        "score": row["score"],
        "sufficient": row["sufficient"],
        "coverage_ratio": row.get("coverage_ratio"),
        "missing_supporting_facts": missing,
        "selected_sentence_ids": row.get("selected_sentence_ids"),
        "evidence_supplied_to_jev": row.get("paragraphs"),
        "diagnosis_hint": diagnosis,
    }
    if previous is not None:
        payload["previous_score"] = previous.get("score")
        payload["previous_coverage_ratio"] = previous.get("coverage_ratio")
        payload["previous_condition"] = previous.get("condition")
    return payload


def plot_distributions(rows: list[dict[str, Any]], plots_dir: Path) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for split in SPLITS:
        for condition in CONDITIONS:
            subset = [row for row in rows if row["split"] == split and row["condition"] == condition]
            if not subset:
                continue
            pos = [row["score"] for row in subset if row["sufficient"]]
            neg = [row["score"] for row in subset if not row["sufficient"]]
            fig, ax = plt.subplots(figsize=(7, 4))
            bins = np.linspace(0, 1, 21)
            ax.hist(neg, bins=bins, alpha=0.6, label="insufficient", color="#b85c38")
            ax.hist(pos, bins=bins, alpha=0.6, label="sufficient", color="#2f6f4e")
            ax.set_title(f"JEV scores: {split} / {condition}")
            ax.set_xlabel("JEV sufficiency score")
            ax.set_ylabel("States")
            ax.legend()
            path = plots_dir / f"score_distribution_{split}_{condition}.png"
            fig.tight_layout()
            fig.savefig(path, dpi=120)
            plt.close(fig)
            written.append(str(path.relative_to(ROOT)))
    return written


def analyse(cfg: dict[str, Any]) -> dict[str, Any]:
    rows = load_joined_rows(cfg)
    primary = float(cfg["thresholds"]["primary_raw_score"])
    comparison = float(cfg["thresholds"]["comparison_raw_score"])
    summary = {
        "n_joined_success_states": len(rows),
        "primary_threshold": primary,
        "comparison_threshold": comparison,
        "by_split_condition": {},
        "by_split_condition_type": {},
        "by_split_condition_step": {},
        "sequential_primary": {},
        "sequential_comparison": {},
        "paired": paired_condition_deltas(rows, primary),
        "failures": find_failure_cases(rows, high=primary, low=0.30),
    }
    table = []
    for split in SPLITS:
        for condition in CONDITIONS:
            subset = [row for row in rows if row["split"] == split and row["condition"] == condition]
            metrics = grouped_metrics(subset, primary)
            comparison_metrics = grouped_metrics(subset, comparison)
            seq = sequential_diagnostics(subset, primary)
            seq_cmp = sequential_diagnostics(subset, comparison)
            summary["by_split_condition"][f"{split}/{condition}"] = {
                "primary": metrics,
                "comparison_threshold": comparison_metrics,
            }
            summary["sequential_primary"][f"{split}/{condition}"] = seq
            summary["sequential_comparison"][f"{split}/{condition}"] = seq_cmp
            questions = len({row["question_id"] for row in subset})
            table.append(
                {
                    "split": split,
                    "condition": condition,
                    "questions": questions,
                    "expected_states": None,
                    "scored_states": len(subset),
                    "failed_states": None,
                    "mean_sufficient_score": metrics["score_sufficient"]["mean"],
                    "mean_insufficient_score": metrics["score_insufficient"]["mean"],
                    "auroc": None if metrics["threshold_independent"] is None else metrics["threshold_independent"]["auroc"],
                    "f1": None if metrics["threshold_metrics"] is None else metrics["threshold_metrics"]["f1"],
                    "premature_stopping_rate": seq["premature_stopping_rate"],
                }
            )
            for qtype in ("bridge", "comparison"):
                typed = [row for row in subset if row["question_type"] == qtype]
                summary["by_split_condition_type"][f"{split}/{condition}/{qtype}"] = grouped_metrics(
                    typed, primary
                )
            for step in range(6):
                stepped = [row for row in subset if row["step"] == step]
                summary["by_split_condition_step"][f"{split}/{condition}/step{step}"] = grouped_metrics(
                    stepped, primary
                )
    plots = plot_distributions(rows, resolve_path(cfg["outputs"]["plots_dir"]))
    summary["plots"] = plots
    summary["summary_table"] = table
    out = output_root(cfg) / "analysis.json"
    write_json(out, summary)
    return summary
