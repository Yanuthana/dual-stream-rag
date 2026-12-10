"""Validation-only threshold sensitivity and dual-stream ablation.

Reads the saved JEV controller and the enriched normal trajectories.
Writes only under outputs/jev_eval/diagnostics/. Does not call JEV, does not
read the condition-overwriting score cache, and does not score the test split.

Threshold rule, applied independently to every scored policy:
  Among thresholds whose sequential validation STOP F1 is within 0.02 of the
  maximum sequential validation STOP F1, choose the lowest premature-stop
  rate. Break remaining ties by higher supporting-fact coverage, then fewer
  retrieval loops.
"""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.stopping_controller import DualStreamController
from src.trajectory_features import FEATURE_NAMES, build_feature_vector

OUT = ROOT / "outputs" / "jev_eval" / "diagnostics"
THRESHOLDS = [i / 20 for i in range(1, 20)]
F1_BAND = 0.02
STREAM_B_NAMES = [name for name in FEATURE_NAMES if name != "stream_a_score"]
VARIANTS = {
    "stream_a_only": ["stream_a_score"],
    "stream_b_only": STREAM_B_NAMES,
    "dual_stream": list(FEATURE_NAMES),
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def round_float(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def feature_row(step: dict[str, Any]) -> dict[str, float]:
    values = build_feature_vector(float(step["stream_a"]["score"]), step["stream_b"])
    return {name: float(value) for name, value in zip(FEATURE_NAMES, values)}


def prepare_questions(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prepared = []
    for traj in trajectories:
        steps = []
        for step in traj["steps"]:
            label = step["label"]
            steps.append(
                {
                    "step": int(step["step"]),
                    "sufficient": bool(label["evidence_sufficient"]),
                    "coverage": float(label["coverage_fraction"]),
                    "features": feature_row(step),
                    "model": step["stream_a"].get("model"),
                }
            )
        prepared.append({"question_id": traj["question_id"], "steps": steps})
    return prepared


def matrix(questions: list[dict[str, Any]], names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    labels = []
    for question in questions:
        for step in question["steps"]:
            rows.append([step["features"][name] for name in names])
            labels.append(1 if step["sufficient"] else 0)
    return np.asarray(rows, dtype=float), np.asarray(labels, dtype=int)


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray) -> tuple[LogisticRegression, dict[str, Any]]:
    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        solver="lbfgs",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(x_train, y_train)
    warning_text = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    info = {
        "converged": len(warning_text) == 0,
        "warnings": warning_text,
        "n_iter": int(np.max(clf.n_iter_)),
    }
    return clf, info


def positive_probability(clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    index = list(clf.classes_).index(1)
    return clf.predict_proba(x)[:, index]


def question_probabilities(
    clf: LogisticRegression,
    questions: list[dict[str, Any]],
    names: list[str],
) -> list[np.ndarray]:
    grouped = []
    for question in questions:
        x = np.asarray(
            [[step["features"][name] for name in names] for step in question["steps"]],
            dtype=float,
        )
        grouped.append(positive_probability(clf, x))
    return grouped


def raw_probabilities(questions: list[dict[str, Any]]) -> list[np.ndarray]:
    return [
        np.asarray([step["features"]["stream_a_score"] for step in question["steps"]], dtype=float)
        for question in questions
    ]


def prf(y_true: list[int], y_pred: list[int]) -> dict[str, float | None]:
    if not y_true:
        return {"precision": None, "recall": None, "f1": None, "false_sufficient_rate": None}
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    false_pos = sum(truth == 0 and pred == 1 for truth, pred in zip(y_true, y_pred))
    true_neg = sum(truth == 0 and pred == 0 for truth, pred in zip(y_true, y_pred))
    denom = false_pos + true_neg
    return {
        "precision": float(precision[0]),
        "recall": float(recall[0]),
        "f1": float(f1[0]),
        "false_sufficient_rate": None if denom == 0 else false_pos / denom,
        "false_sufficient_n": false_pos,
        "insufficient_n": denom,
    }


def evaluate_policy(
    questions: list[dict[str, Any]],
    scores: list[np.ndarray] | None,
    threshold: float | None,
) -> dict[str, Any]:
    """Score one validation policy.

    A numeric threshold stops at the first step whose score reaches it.
    threshold=None is the fixed budget: always use the last saved step.
    """
    y_independent_true: list[int] = []
    y_independent_pred: list[int] = []
    y_sequential_true: list[int] = []
    y_sequential_pred: list[int] = []
    premature = 0
    recoverable = 0
    successful = 0
    loops = []
    coverage = []
    unnecessary = []
    outcomes = []

    for index, question in enumerate(questions):
        steps = question["steps"]
        last = len(steps) - 1
        if threshold is None:
            chosen = last
            step_scores = None
        else:
            step_scores = scores[index]
            chosen = last
            for step_index, score in enumerate(step_scores):
                if float(score) >= threshold:
                    chosen = step_index
                    break

        earliest = next((item["step"] for item in steps if item["sufficient"]), None)
        chosen_step = steps[chosen]
        stopped_early = chosen < last
        is_premature = stopped_early and not chosen_step["sufficient"]
        is_recoverable = is_premature and earliest is not None and earliest > chosen_step["step"]
        is_successful = stopped_early and chosen_step["sufficient"]
        premature += int(is_premature)
        recoverable += int(is_recoverable)
        successful += int(is_successful)
        loops.append(chosen_step["step"] + 1)
        coverage.append(chosen_step["coverage"])
        if earliest is not None:
            unnecessary.append(max(0, chosen_step["step"] - earliest))

        for step_index, step in enumerate(steps):
            truth = 1 if step["sufficient"] else 0
            y_sequential_true.append(truth)
            y_sequential_pred.append(1 if step["step"] >= chosen_step["step"] else 0)
            if step_scores is not None:
                y_independent_true.append(truth)
                y_independent_pred.append(1 if float(step_scores[step_index]) >= threshold else 0)

        outcomes.append(
            {
                "question_id": question["question_id"],
                "stopping_step": chosen_step["step"],
                "sufficient": chosen_step["sufficient"],
                "coverage": chosen_step["coverage"],
                "premature": is_premature,
                "recoverable": is_recoverable,
                "successful_early": is_successful,
            }
        )

    n = len(questions)
    never_complete = sum(1 for question in questions if not any(step["sufficient"] for step in question["steps"]))
    independent = prf(y_independent_true, y_independent_pred) if scores is not None else None
    sequential = prf(y_sequential_true, y_sequential_pred)
    return {
        "threshold": threshold,
        "n_questions": n,
        "independent_stop_precision": None if independent is None else independent["precision"],
        "independent_stop_recall": None if independent is None else independent["recall"],
        "independent_stop_f1": None if independent is None else independent["f1"],
        "independent_false_sufficient_rate": None if independent is None else independent["false_sufficient_rate"],
        "sequential_stop_precision": sequential["precision"],
        "sequential_stop_recall": sequential["recall"],
        "sequential_stop_f1": sequential["f1"],
        "false_sufficient_rate": sequential["false_sufficient_rate"],
        "false_sufficient_n": sequential["false_sufficient_n"],
        "insufficient_n": sequential["insufficient_n"],
        "premature_stop_n": premature,
        "premature_stop_rate": premature / n,
        "recoverable_premature_n": recoverable,
        "recoverable_premature_stop_rate": recoverable / n,
        "successful_early_n": successful,
        "successful_early_stop_rate": successful / n,
        "avg_retrieval_loops": float(np.mean(loops)),
        "avg_unnecessary_loops": None if not unnecessary else float(np.mean(unnecessary)),
        "unnecessary_loops_n": len(unnecessary),
        "supporting_fact_coverage": float(np.mean(coverage)),
        "n_never_complete": never_complete,
        "outcomes": outcomes,
    }


def select_threshold(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_f1 = max(row["sequential_stop_f1"] for row in rows)
    floor = best_f1 - F1_BAND
    eligible = [row for row in rows if row["sequential_stop_f1"] >= floor - 1e-12]
    ranked = sorted(
        eligible,
        key=lambda row: (
            row["premature_stop_rate"],
            -row["supporting_fact_coverage"],
            row["avg_retrieval_loops"],
            row["threshold"],
        ),
    )
    chosen = ranked[0]
    tied = [
        row["threshold"]
        for row in ranked
        if (
            row["premature_stop_rate"] == chosen["premature_stop_rate"]
            and row["supporting_fact_coverage"] == chosen["supporting_fact_coverage"]
            and row["avg_retrieval_loops"] == chosen["avg_retrieval_loops"]
        )
    ]
    return {
        "rule": (
            "Among thresholds whose sequential validation STOP F1 is within "
            "0.02 of the maximum, select the lowest premature stopping rate. "
            "Break remaining ties by higher supporting-fact coverage, then "
            "fewer retrieval loops."
        ),
        "max_sequential_stop_f1": best_f1,
        "eligibility_floor": floor,
        "eligible_thresholds": [row["threshold"] for row in eligible],
        "ranked_eligible_thresholds": [row["threshold"] for row in ranked],
        "thresholds_tied_on_all_three_keys": tied,
        "selected_threshold": chosen["threshold"],
        "selected": {key: value for key, value in chosen.items() if key != "outcomes"},
    }


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    skip = {"outcomes"}
    published = {}
    for key, value in row.items():
        if key in skip:
            continue
        published[key] = round_float(value) if isinstance(value, float) else value
    return published


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def feature_report(questions: list[dict[str, Any]], split_name: str) -> list[dict[str, Any]]:
    columns = {name: [] for name in FEATURE_NAMES}
    labels = []
    for question in questions:
        for step in question["steps"]:
            labels.append(1 if step["sufficient"] else 0)
            for name in FEATURE_NAMES:
                columns[name].append(step["features"][name])
    labels_arr = np.asarray(labels)
    report = []
    for name in FEATURE_NAMES:
        values = np.asarray(columns[name], dtype=float)
        sufficient = values[labels_arr == 1]
        insufficient = values[labels_arr == 0]
        report.append(
            {
                "split": split_name,
                "feature": name,
                "n": int(values.size),
                "mean": round_float(values.mean()),
                "std": round_float(values.std()),
                "min": round_float(values.min()),
                "max": round_float(values.max()),
                "n_unique": int(len(np.unique(np.round(values, 8)))),
                "constant": bool(values.std() == 0),
                "positive_rate": round_float(np.mean(values > 0)),
                "mean_when_sufficient": round_float(sufficient.mean()) if sufficient.size else None,
                "mean_when_insufficient": round_float(insufficient.mean()) if insufficient.size else None,
            }
        )
    return report


def coefficient_report(
    names: list[str],
    clf: LogisticRegression,
    x_train: np.ndarray,
) -> list[dict[str, Any]]:
    coef = clf.coef_[0]
    std = x_train.std(axis=0)
    rows = []
    for index, name in enumerate(names):
        rows.append(
            {
                "feature": name,
                "coefficient": round_float(coef[index]),
                "train_std": round_float(std[index]),
                "coefficient_times_train_std": round_float(coef[index] * std[index]),
            }
        )
    rows.append(
        {
            "feature": "intercept",
            "coefficient": round_float(clf.intercept_[0]),
            "train_std": None,
            "coefficient_times_train_std": None,
        }
    )
    return rows


def attribution(
    clf: LogisticRegression,
    names: list[str],
    questions: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    threshold: float,
) -> dict[str, Any]:
    """Linear contribution of each block at the validation stopping step."""
    if "stream_a_score" not in names:
        return {"applicable": False, "reason": "This variant has no Stream A coefficient."}
    name_index = {name: index for index, name in enumerate(names)}
    coef = clf.coef_[0]
    intercept = float(clf.intercept_[0])
    boundary = float(np.log(threshold / (1.0 - threshold)))
    groups = {"score_crossed_threshold": [], "premature": [], "successful_early": []}
    for question, outcome in zip(questions, outcomes):
        step = next(item for item in question["steps"] if item["step"] == outcome["stopping_step"])
        values = np.asarray([step["features"][name] for name in names], dtype=float)
        contrib = coef * values
        stream_a = float(contrib[name_index["stream_a_score"]])
        stream_b = float(sum(contrib[index] for index, name in enumerate(names) if name != "stream_a_score"))
        record = {
            "stream_a_log_odds": stream_a,
            "stream_b_log_odds": stream_b,
            "stream_a_alone_clears_threshold": intercept + stream_a >= boundary,
            "stream_b_alone_clears_threshold": intercept + stream_b >= boundary,
        }
        probability = float(clf.predict_proba(values.reshape(1, -1))[0, list(clf.classes_).index(1)])
        if probability >= threshold:
            groups["score_crossed_threshold"].append(record)
        if outcome["premature"]:
            groups["premature"].append(record)
        if outcome["successful_early"]:
            groups["successful_early"].append(record)

    def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            return {"n": 0}
        return {
            "n": len(records),
            "mean_stream_a_log_odds": round_float(np.mean([row["stream_a_log_odds"] for row in records])),
            "mean_stream_b_log_odds": round_float(np.mean([row["stream_b_log_odds"] for row in records])),
            "stream_a_alone_clears_threshold_n": sum(row["stream_a_alone_clears_threshold"] for row in records),
            "stream_b_alone_clears_threshold_n": sum(row["stream_b_alone_clears_threshold"] for row in records),
        }

    return {
        "applicable": True,
        "threshold": threshold,
        "decision_log_odds": round_float(boundary),
        "intercept": round_float(intercept),
        "groups": {name: summarise(records) for name, records in groups.items()},
    }


def decision_differences(
    left_name: str,
    left: list[dict[str, Any]],
    right_name: str,
    right: list[dict[str, Any]],
) -> dict[str, Any]:
    by_right = {row["question_id"]: row for row in right}
    step_diff = 0
    left_only_sufficient = 0
    right_only_sufficient = 0
    left_only_premature = 0
    right_only_premature = 0
    for row in left:
        other = by_right[row["question_id"]]
        if row["stopping_step"] != other["stopping_step"]:
            step_diff += 1
        if row["sufficient"] and not other["sufficient"]:
            left_only_sufficient += 1
        if other["sufficient"] and not row["sufficient"]:
            right_only_sufficient += 1
        if row["premature"] and not other["premature"]:
            left_only_premature += 1
        if other["premature"] and not row["premature"]:
            right_only_premature += 1
    return {
        "left": left_name,
        "right": right_name,
        "n_questions": len(left),
        "stopping_step_differs_n": step_diff,
        f"{left_name}_only_sufficient_n": left_only_sufficient,
        f"{right_name}_only_sufficient_n": right_only_sufficient,
        f"{left_name}_only_premature_n": left_only_premature,
        f"{right_name}_only_premature_n": right_only_premature,
    }


def plot_sensitivity(rows: list[dict[str, Any]], selected: float, path: Path) -> None:
    thresholds = [row["threshold"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    left, right = axes
    left.plot(thresholds, [row["independent_stop_f1"] for row in rows], marker="o", label="Independent STOP F1")
    left.plot(thresholds, [row["sequential_stop_f1"] for row in rows], marker="o", label="Sequential STOP F1")
    left.axvline(selected, color="0.3", linestyle="--", label=f"Selected {selected:.2f}")
    left.set_xlabel("Controller probability threshold")
    left.set_ylabel("STOP-class F1")
    left.set_ylim(0, 1)
    left.set_title("Validation STOP F1")
    left.legend(fontsize=8)
    right.plot(thresholds, [row["premature_stop_rate"] for row in rows], marker="o", label="Premature stop rate")
    right.plot(
        thresholds,
        [row["recoverable_premature_stop_rate"] for row in rows],
        marker="o",
        label="Recoverable premature rate",
    )
    right.plot(
        thresholds,
        [row["successful_early_stop_rate"] for row in rows],
        marker="o",
        label="Successful early-stop rate",
    )
    right.plot(
        thresholds,
        [row["supporting_fact_coverage"] for row in rows],
        marker="o",
        label="Supporting-fact coverage",
    )
    right.axvline(selected, color="0.3", linestyle="--", label=f"Selected {selected:.2f}")
    right.set_xlabel("Controller probability threshold")
    right.set_ylabel("Rate or coverage")
    right.set_ylim(0, 1)
    right.set_title("Validation stopping outcomes")
    right.legend(fontsize=8)
    fig.suptitle("Saved dual-stream controller, 40 normal validation questions")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ablation_curves(
    curves: dict[str, list[dict[str, Any]]],
    selected: dict[str, float],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for name, rows in curves.items():
        thresholds = [row["threshold"] for row in rows]
        axes[0].plot(thresholds, [row["sequential_stop_f1"] for row in rows], marker="o", label=name)
        axes[1].plot(thresholds, [row["premature_stop_rate"] for row in rows], marker="o", label=name)
        axes[0].scatter([selected[name]], [
            next(row["sequential_stop_f1"] for row in rows if row["threshold"] == selected[name])
        ], s=40)
        axes[1].scatter([selected[name]], [
            next(row["premature_stop_rate"] for row in rows if row["threshold"] == selected[name])
        ], s=40)
    for axis, title, ylabel in (
        (axes[0], "Sequential validation STOP F1", "STOP-class F1"),
        (axes[1], "Validation premature stopping rate", "Premature stopping rate"),
    ):
        axis.set_xlabel("Decision threshold")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0, 1)
        axis.set_title(title)
        axis.legend(fontsize=8)
    fig.suptitle("Validation threshold curves, 40 normal questions")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_selected_bars(summary_rows: list[dict[str, Any]], path: Path) -> None:
    labels = [row["method"] for row in summary_rows]
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(10.5, 4.4), constrained_layout=True)
    series = [
        ("sequential_stop_f1", "Sequential STOP F1"),
        ("premature_stop_rate", "Premature stop rate"),
        ("supporting_fact_coverage", "Supporting-fact coverage"),
        ("successful_early_stop_rate", "Successful early-stop rate"),
    ]
    for index, (key, label) in enumerate(series):
        ax.bar(x + (index - 1.5) * width, [row[key] for row in summary_rows], width, label=label)
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate or score")
    ax.set_title("Selected validation operating points")
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_coefficients(reports: dict[str, list[dict[str, Any]]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
    features = list(FEATURE_NAMES)
    y = np.arange(len(features))
    height = 0.25
    for index, (name, rows) in enumerate(reports.items()):
        by_name = {row["feature"]: row["coefficient_times_train_std"] or 0.0 for row in rows}
        values = [by_name.get(feature, 0.0) for feature in features]
        ax.barh(y + (index - 1) * height, values, height, label=name)
    ax.set_yticks(y, features)
    ax.axvline(0, color="0.4", linewidth=0.8)
    ax.set_xlabel("Coefficient × training-set standard deviation")
    ax.set_title("Standardised coefficient magnitude on the training steps")
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    splits = json.loads((ROOT / "data" / "splits.json").read_text(encoding="utf-8"))
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Split ids overlap.")
    if len(train_ids) != 100 or len(val_ids) != 40 or len(test_ids) != 60:
        raise RuntimeError("Unexpected split sizes.")

    enriched = load_jsonl(ROOT / "outputs" / "jev_eval" / "enriched_jev" / "normal.jsonl")
    by_id = {row["question_id"]: row for row in enriched}
    missing = (train_ids | val_ids) - set(by_id)
    if missing:
        raise RuntimeError(f"{len(missing)} train or validation ids are missing from the enriched file.")
    models = {
        step["stream_a"].get("model")
        for row in enriched
        if row["question_id"] in train_ids or row["question_id"] in val_ids
        for step in row["steps"]
    }
    if models != {"jev-1.14.0"}:
        raise RuntimeError(f"Expected only jev-1.14.0 scores, found {sorted(models)}.")

    train_q = prepare_questions([by_id[qid] for qid in splits["train"]])
    val_q = prepare_questions([by_id[qid] for qid in splits["val"]])
    used_ids = {question["question_id"] for question in train_q + val_q}
    if used_ids & test_ids:
        raise RuntimeError("Test ids entered the diagnostic set.")

    saved = DualStreamController.load(
        ROOT / "outputs" / "jev_eval" / "models" / "controller_normal_logistic_regression.json"
    )
    saved_probs = question_probabilities(saved.classifier, val_q, list(FEATURE_NAMES))
    phase1_rows = [evaluate_policy(val_q, saved_probs, threshold) for threshold in THRESHOLDS]
    phase1_selection = select_threshold(phase1_rows)
    phase1_public = [public_row(row) for row in phase1_rows]
    write_json(OUT / "phase1_threshold_sensitivity.json", {
        "controller": "saved dual-stream logistic regression",
        "source_model": "outputs/jev_eval/models/controller_normal_logistic_regression.json",
        "scores": "outputs/jev_eval/enriched_jev/normal.jsonl",
        "split": "validation",
        "n_questions": 40,
        "test_questions_used": 0,
        "thresholds": THRESHOLDS,
        "published_training_threshold": saved.threshold,
        "selection": {
            key: value
            for key, value in phase1_selection.items()
            if key != "selected"
        } | {"selected": public_row(phase1_selection["selected"])},
        "rows": phase1_public,
    })
    write_csv(OUT / "phase1_threshold_sensitivity.csv", phase1_public)
    plot_sensitivity(
        phase1_rows,
        phase1_selection["selected_threshold"],
        OUT / "plots" / "phase1_threshold_sensitivity.png",
    )

    x_train_full, y_train = matrix(train_q, list(FEATURE_NAMES))
    x_val_full, y_val = matrix(val_q, list(FEATURE_NAMES))
    train_features = feature_report(train_q, "train")
    val_features = feature_report(val_q, "validation")

    ablation_curves = {}
    selected_outcomes = {}
    model_payloads = {}
    coefficient_payloads = {}
    fitted = {}
    fit_info = {}

    for variant, names in VARIANTS.items():
        indexes = [FEATURE_NAMES.index(name) for name in names]
        x_train = x_train_full[:, indexes]
        clf, info = fit_logistic(x_train, y_train)
        fitted[variant] = clf
        fit_info[variant] = info
        probs = question_probabilities(clf, val_q, names)
        rows = [evaluate_policy(val_q, probs, threshold) for threshold in THRESHOLDS]
        selection = select_threshold(rows)
        chosen_threshold = selection["selected_threshold"]
        chosen_eval = next(row for row in rows if row["threshold"] == chosen_threshold)
        ablation_curves[variant] = rows
        selected_outcomes[variant] = chosen_eval["outcomes"]
        coef_rows = coefficient_report(names, clf, x_train)
        coefficient_payloads[variant] = coef_rows
        model_payloads[variant] = {
            "variant": variant,
            "feature_names": names,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42,
            "train_n_questions": 100,
            "train_n_steps": int(len(y_train)),
            "val_n_questions": 40,
            "val_n_steps": int(len(y_val)),
            "train_class_counts": {"0": int(np.sum(y_train == 0)), "1": int(np.sum(y_train == 1))},
            "val_class_counts": {"0": int(np.sum(y_val == 0)), "1": int(np.sum(y_val == 1))},
            "coefficients": coef_rows,
            "fit": info,
            "selection": {
                key: value for key, value in selection.items() if key != "selected"
            } | {"selected": public_row(selection["selected"])},
            "validation_at_selected_threshold": public_row(chosen_eval),
            "threshold_sweep": [public_row(row) for row in rows],
        }
        write_json(OUT / "models" / f"{variant}.json", {
            "variant": variant,
            "feature_names": names,
            "threshold": chosen_threshold,
            "intercept": round_float(clf.intercept_[0]),
            "coefficients": {row["feature"]: row["coefficient"] for row in coef_rows if row["feature"] != "intercept"},
            "classes": [int(value) for value in clf.classes_],
            "class_weight": "balanced",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42,
        })
        write_csv(OUT / f"threshold_sensitivity_{variant}.csv", [public_row(row) for row in rows])

    raw_rows = [evaluate_policy(val_q, raw_probabilities(val_q), threshold) for threshold in THRESHOLDS]
    raw_selection = select_threshold(raw_rows)
    raw_chosen = next(row for row in raw_rows if row["threshold"] == raw_selection["selected_threshold"])
    selected_outcomes["raw_jev"] = raw_chosen["outcomes"]
    ablation_curves["raw_jev"] = raw_rows
    write_csv(OUT / "threshold_sensitivity_raw_jev.csv", [public_row(row) for row in raw_rows])

    fixed = evaluate_policy(val_q, None, None)
    selected_outcomes["fixed_budget"] = fixed["outcomes"]

    raw_coef_diff = np.abs(saved.classifier.coef_[0] - fitted["dual_stream"].coef_[0])
    coef_abs_diff = {
        name: round_float(float(raw_coef_diff[index]))
        for index, name in enumerate(FEATURE_NAMES)
    }

    summary_methods = []
    for name, rows, selection in (
        ("saved_dual_stream", phase1_rows, phase1_selection),
        ("stream_a_only", ablation_curves["stream_a_only"], select_threshold(ablation_curves["stream_a_only"])),
        ("stream_b_only", ablation_curves["stream_b_only"], select_threshold(ablation_curves["stream_b_only"])),
        ("dual_stream_refit", ablation_curves["dual_stream"], select_threshold(ablation_curves["dual_stream"])),
        ("raw_jev", raw_rows, raw_selection),
    ):
        chosen = next(row for row in rows if row["threshold"] == selection["selected_threshold"])
        public = public_row(chosen)
        public["method"] = name
        summary_methods.append(public)
    fixed_public = public_row(fixed)
    fixed_public["method"] = "fixed_budget"
    summary_methods.append(fixed_public)

    comparisons = [
        decision_differences("dual_stream_refit", selected_outcomes["dual_stream"], "stream_a_only", selected_outcomes["stream_a_only"]),
        decision_differences("dual_stream_refit", selected_outcomes["dual_stream"], "stream_b_only", selected_outcomes["stream_b_only"]),
        decision_differences("dual_stream_refit", selected_outcomes["dual_stream"], "raw_jev", selected_outcomes["raw_jev"]),
        decision_differences("stream_a_only", selected_outcomes["stream_a_only"], "raw_jev", selected_outcomes["raw_jev"]),
        decision_differences("dual_stream_refit", selected_outcomes["dual_stream"], "fixed_budget", selected_outcomes["fixed_budget"]),
    ]

    historical_independent = next(row for row in phase1_rows if abs(row["threshold"] - 0.30) < 1e-12)
    if historical_independent["premature_stop_n"] != 17:
        raise RuntimeError("Validation replay at 0.30 did not reproduce 17 premature stops.")
    if abs(historical_independent["independent_stop_f1"] - 0.7729083665338645) > 1e-9:
        raise RuntimeError("Independent STOP F1 at 0.30 did not reproduce the saved validation sweep.")

    dual_clf = fitted["dual_stream"]
    dual_threshold = select_threshold(ablation_curves["dual_stream"])["selected_threshold"]
    dual_attr = attribution(
        dual_clf,
        list(FEATURE_NAMES),
        val_q,
        selected_outcomes["dual_stream"],
        dual_threshold,
    )

    historical_030 = public_row(next(row for row in phase1_rows if abs(row["threshold"] - 0.30) < 1e-12))
    historical_raw_040 = public_row(next(row for row in raw_rows if abs(row["threshold"] - 0.40) < 1e-12))

    summary = {
        "test_questions_used": 0,
        "jev_model_in_train_and_validation_scores": "jev-1.14.0",
        "phase1": {
            "source_model": "outputs/jev_eval/models/controller_normal_logistic_regression.json",
            "previously_published_threshold": saved.threshold,
            "selection": {
                key: value for key, value in phase1_selection.items() if key != "selected"
            } | {"selected": public_row(phase1_selection["selected"])},
            "historical_threshold_0_30": historical_030,
        },
        "phase2": {
            "training": fit_info,
            "saved_controller_matches_refit": bool(
                np.max(raw_coef_diff) < 1e-8
                and abs(float(saved.classifier.intercept_[0]) - float(dual_clf.intercept_[0])) < 1e-8
            ),
            "coefficient_absolute_difference_versus_saved": coef_abs_diff,
            "intercept_absolute_difference_versus_saved": round_float(
                abs(float(saved.classifier.intercept_[0]) - float(dual_clf.intercept_[0]))
            ),
            "methods": summary_methods,
            "historical_raw_jev_threshold_0_40": historical_raw_040,
            "question_level_differences": comparisons,
            "dual_stream_validation_attribution": dual_attr,
        },
        "features": {
            "train": train_features,
            "validation": val_features,
            "coefficients": coefficient_payloads,
        },
        "fixed_budget": fixed_public,
        "n_validation_questions_never_complete": fixed["n_never_complete"],
    }
    write_json(OUT / "validation_summary.json", summary)
    write_csv(
        OUT / "ablation_validation.csv",
        [{key: value for key, value in row.items() if key != "outcomes"} for row in summary_methods],
    )
    write_json(OUT / "models" / "dual_stream_training_meta.json", model_payloads["dual_stream"])
    write_json(OUT / "models" / "stream_a_only_training_meta.json", model_payloads["stream_a_only"])
    write_json(OUT / "models" / "stream_b_only_training_meta.json", model_payloads["stream_b_only"])
    write_json(OUT / "feature_diagnostics.json", {
        "train": train_features,
        "validation": val_features,
        "coefficients": coefficient_payloads,
        "dual_stream_validation_attribution": dual_attr,
    })

    plot_ablation_curves(
        {
            "Stream A only": ablation_curves["stream_a_only"],
            "Stream B only": ablation_curves["stream_b_only"],
            "Dual stream": ablation_curves["dual_stream"],
            "Raw JEV score": raw_rows,
        },
        {
            "Stream A only": select_threshold(ablation_curves["stream_a_only"])["selected_threshold"],
            "Stream B only": select_threshold(ablation_curves["stream_b_only"])["selected_threshold"],
            "Dual stream": select_threshold(ablation_curves["dual_stream"])["selected_threshold"],
            "Raw JEV score": raw_selection["selected_threshold"],
        },
        OUT / "plots" / "phase2_threshold_curves.png",
    )
    plot_selected_bars(summary_methods, OUT / "plots" / "phase2_selected_operating_points.png")
    plot_coefficients(coefficient_payloads, OUT / "plots" / "phase2_standardised_coefficients.png")

    print(json.dumps({
        "phase1_selected_threshold": phase1_selection["selected_threshold"],
        "phase1_eligible": phase1_selection["ranked_eligible_thresholds"],
        "methods": [
            {
                "method": row["method"],
                "threshold": row["threshold"],
                "sequential_f1": row["sequential_stop_f1"],
                "premature": row["premature_stop_rate"],
                "coverage": row["supporting_fact_coverage"],
                "loops": row["avg_retrieval_loops"],
            }
            for row in summary_methods
        ],
        "refit_matches_saved": summary["phase2"]["saved_controller_matches_refit"],
    }, indent=2))


if __name__ == "__main__":
    main()
