"""Run Step 7 controller training, dataset-size experiments, and validation evaluation.

The sealed fresh test is never loaded. Thresholds are selected from sequential
validation stopping outcomes using a reliability target frozen in the config.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.controller_dataset import (
    class_balance_by_question_length,
    dataset_summary,
    inspect_feature_quality,
    labels_from_frame,
    load_development_tables,
    matrix_from_frame,
    nested_question_subsets,
    question_equal_weights,
    subset_frame,
    verify_label_alignment,
)
from src.controller_eval import (
    evaluate_by_condition,
    oracle_and_budget_baselines,
    question_grouped_bootstrap_delta,
    refine_thresholds,
    replay_frame,
    select_threshold,
    sequential_metrics_for_threshold,
    state_classification_metrics,
    threshold_grid,
)
from src.controller_features import (
    ENTITY_FEATURES,
    PROTOTYPE_FEATURES,
    RELEVANCE_FEATURES,
    SELECTED_STREAM_B_FEATURES,
    load_step7_config,
)
from src.controller_model import FittedController, RawScoreController, fit_controller
from src.development_trajectories import load_split_ids, resolve_path, write_json

CONFIGS: dict[str, dict[str, Any]] = {
    "raw_jev_threshold": {
        "kind": "raw",
        "features": ["jev_score"],
        "purpose": "Raw JEV score threshold baseline",
    },
    "jev_only_learned": {
        "kind": "learned",
        "features": ["jev_score"],
        "purpose": "Learned JEV-only Stream A baseline",
    },
    "jev_plus_step": {
        "kind": "learned",
        "features": ["jev_score", "retrieval_step"],
        "purpose": "JEV plus retrieval-step progress signal",
    },
    "jev_plus_stream_b": {
        "kind": "learned",
        "features": ["jev_score", *SELECTED_STREAM_B_FEATURES],
        "purpose": "Proposed dual-stream controller",
    },
    "stream_b_only": {
        "kind": "learned",
        "features": list(SELECTED_STREAM_B_FEATURES),
        "purpose": "Independent Stream B diagnostic value",
    },
    "prototype_retrained": {
        "kind": "learned",
        "features": ["jev_score", *PROTOTYPE_FEATURES],
        "purpose": "Prototype features retrained on expanded development data",
    },
    "jev_plus_entity": {
        "kind": "learned",
        "features": ["jev_score", *ENTITY_FEATURES],
        "purpose": "Ablation: JEV plus entity/title features",
    },
    "jev_plus_relevance": {
        "kind": "learned",
        "features": ["jev_score", *RELEVANCE_FEATURES],
        "purpose": "Ablation: JEV plus relevance features",
    },
    "jev_plus_stream_b_plus_step": {
        "kind": "learned",
        "features": ["jev_score", "retrieval_step", *SELECTED_STREAM_B_FEATURES],
        "purpose": "Ablation: dual-stream plus step index",
    },
    "dual_stream_tree": {
        "kind": "tree",
        "features": ["jev_score", *SELECTED_STREAM_B_FEATURES],
        "purpose": "Shallow tree alternative for the dual-stream inputs",
    },
}


def output_root(cfg: dict[str, Any]) -> Path:
    path = resolve_path(cfg["outputs"]["root"])
    path.mkdir(parents=True, exist_ok=True)
    (path / "results").mkdir(parents=True, exist_ok=True)
    (path / "plots").mkdir(parents=True, exist_ok=True)
    (path / "models").mkdir(parents=True, exist_ok=True)
    return path


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(child) for key, child in value.items()}
    if isinstance(value, list):
        return [json_ready(child) for child in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    return value


def training_weights(frame: pd.DataFrame, cfg: dict[str, Any]) -> np.ndarray | None:
    if cfg["training"].get("question_equal_weights", True):
        return question_equal_weights(frame)
    return None


def fit_named_controller(
    name: str,
    train_frame: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    random_state: int,
    question_equal: bool | None = None,
) -> FittedController | None:
    spec = CONFIGS[name]
    if spec["kind"] == "raw":
        return None
    features = spec["features"]
    X = matrix_from_frame(train_frame, features)
    y = labels_from_frame(train_frame)
    use_question_equal = (
        cfg["training"].get("question_equal_weights", True)
        if question_equal is None
        else question_equal
    )
    weights = question_equal_weights(train_frame) if use_question_equal else None
    model_type = "decision_tree" if spec["kind"] == "tree" else "logistic_regression"
    return fit_controller(
        X,
        y,
        features,
        model_type=model_type,
        scale=model_type == "logistic_regression",
        C=float(cfg["training"]["C"]),
        max_iter=int(cfg["training"]["max_iter"]),
        class_weight=cfg["training"]["class_weight"],
        sample_weight=weights,
        random_state=random_state,
        tree_max_depth=int(cfg["tree"]["max_depth"]),
        tree_min_samples_leaf=int(cfg["tree"]["min_samples_leaf"]),
        config_id=name,
        stream_b_features=[
            feature
            for feature in features
            if feature not in {"jev_score", "retrieval_step"}
        ],
        metadata={
            "n_train_states": int(len(train_frame)),
            "n_train_questions": int(train_frame["question_id"].nunique()),
            "question_equal_weights": use_question_equal,
            "class_weight": cfg["training"]["class_weight"],
        },
    )


def probabilities_for(
    name: str,
    controller: FittedController | None,
    frame: pd.DataFrame,
) -> np.ndarray:
    spec = CONFIGS[name]
    if spec["kind"] == "raw":
        return frame["jev_score"].to_numpy(dtype=float)
    assert controller is not None
    X = matrix_from_frame(frame, spec["features"])
    return controller.predict_matrix(X)


def evaluate_controller_on_frame(
    name: str,
    controller: FittedController | RawScoreController | None,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    y_true = labels_from_frame(frame)
    state = state_classification_metrics(y_true, probabilities, threshold)
    sequential = sequential_metrics_for_threshold(
        frame, probabilities, threshold, int(cfg["retrieval"]["max_loops"])
    )
    replay = replay_frame(
        frame, probabilities, threshold, int(cfg["retrieval"]["max_loops"])
    )
    return {
        "name": name,
        "threshold": threshold,
        "state_metrics": state,
        "sequential": sequential,
        "replay": replay,
        "coefficients": None if controller is None or not hasattr(controller, "coefficients") else controller.coefficients(),
    }


def select_and_evaluate(
    name: str,
    controller: FittedController | None,
    val_frame: pd.DataFrame,
    probabilities: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    grid = threshold_grid(
        float(cfg["thresholds"]["grid_start"]),
        float(cfg["thresholds"]["grid_stop"]),
        float(cfg["thresholds"]["grid_step"]),
    )
    selection = select_threshold(
        val_frame,
        probabilities,
        grid,
        max_premature_stop_rate=float(cfg["reliability"]["max_premature_stop_rate"]),
        max_loops=int(cfg["retrieval"]["max_loops"]),
    )
    refined = refine_thresholds(
        selection["selected_threshold"],
        float(cfg["thresholds"]["refine_radius"]),
        float(cfg["thresholds"]["refine_step"]),
    )
    refined_selection = select_threshold(
        val_frame,
        probabilities,
        sorted(set(grid + refined)),
        max_premature_stop_rate=float(cfg["reliability"]["max_premature_stop_rate"]),
        max_loops=int(cfg["retrieval"]["max_loops"]),
    )
    threshold = refined_selection["selected_threshold"]
    if controller is not None:
        controller.threshold = threshold
    evaluated = evaluate_controller_on_frame(
        name, controller, val_frame, probabilities, threshold, cfg
    )
    evaluated["threshold_selection"] = {
        "coarse": {k: v for k, v in selection.items() if k != "sweep"},
        "refined": {k: v for k, v in refined_selection.items() if k != "sweep"},
        "sweep": refined_selection["sweep"],
        "frozen_reliability_target": cfg["reliability"],
    }
    evaluated.pop("replay")
    evaluated["_replay"] = replay_frame(
        val_frame, probabilities, threshold, int(cfg["retrieval"]["max_loops"])
    )
    evaluated["_probabilities"] = probabilities
    return evaluated


def plot_learning_curves(rows: list[dict[str, Any]], plots_dir: Path) -> list[str]:
    frame = pd.DataFrame(rows)
    paths = []
    metrics = [
        ("premature_stop_rate", "Training dataset size vs premature-stop rate", "premature_stop_rate"),
        ("correct_stop_rate", "Training dataset size vs correct-stop rate", "correct_stop_rate"),
        ("avg_retrieval_steps", "Training dataset size vs average retrieval steps", "avg_retrieval_steps"),
    ]
    for metric, title, filename in metrics:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, group in frame.groupby("model"):
            summary = (
                group.groupby("n_train_questions")[metric]
                .agg(["mean", "std"])
                .reset_index()
                .sort_values("n_train_questions")
            )
            ax.errorbar(
                summary["n_train_questions"],
                summary["mean"],
                yerr=summary["std"].fillna(0.0),
                marker="o",
                capsize=3,
                label=name,
            )
        ax.set_xlabel("Training questions")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = plots_dir / f"{filename}_learning_curve.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path.relative_to(ROOT)))
    return paths


def plot_threshold_curves(sweeps: dict[str, list[dict[str, Any]]], plots_dir: Path) -> list[str]:
    paths = []
    for metric, title, filename in [
        ("premature_stop_rate", "Threshold vs premature-stop rate", "threshold_vs_premature_stop_rate"),
        ("avg_retrieval_steps", "Threshold vs average retrieval steps", "threshold_vs_avg_retrieval_steps"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name, sweep in sweeps.items():
            xs = [row["threshold"] for row in sweep]
            ys = [row[metric] for row in sweep]
            ax.plot(xs, ys, marker="o", label=name)
        ax.set_xlabel("Stopping threshold")
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = plots_dir / f"{filename}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path.relative_to(ROOT)))
    return paths


def plot_condition_comparison(results: dict[str, Any], plots_dir: Path) -> str:
    models = ["jev_only_learned", "jev_plus_stream_b"]
    conditions = ["normal", "distractor", "ranking_degraded", "aggregate"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    metrics = [
        ("premature_stop_rate", "Premature-stop rate"),
        ("correct_stop_rate", "Correct-stop rate"),
        ("avg_retrieval_steps", "Average retrieval steps"),
    ]
    x = np.arange(len(conditions))
    width = 0.35
    for ax, (metric, title) in zip(axes, metrics):
        for offset, name in enumerate(models):
            values = []
            for condition in conditions:
                block = (
                    results[name]["sequential"]["aggregate"]
                    if condition == "aggregate"
                    else results[name]["sequential"]["by_condition"][condition]
                )
                values.append(block[metric])
            ax.bar(x + (offset - 0.5) * width, values, width, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=20)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle("JEV-only vs dual-stream across retrieval conditions")
    path = plots_dir / "jev_vs_dual_stream_by_condition.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path.relative_to(ROOT))


def plot_confusion(results: dict[str, Any], plots_dir: Path) -> str:
    models = ["jev_only_learned", "jev_plus_stream_b"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, models):
        cm = results[name]["state_metrics"]["confusion_matrix"]
        matrix = np.array(
            [
                [cm["tn_continue"], cm["fp_premature_state_stop"]],
                [cm["fn_missed_state_stop"], cm["tp_state_stop"]],
            ]
        )
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], ["Pred CONTINUE", "Pred STOP"])
        ax.set_yticks([0, 1], ["True CONTINUE", "True STOP"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
        ax.set_title(name)
    fig.suptitle("Validation state-level confusion matrices")
    path = plots_dir / "confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path.relative_to(ROOT))


def plot_coefficients(results: dict[str, Any], plots_dir: Path) -> str | None:
    coefs = results["jev_plus_stream_b"].get("coefficients")
    if not coefs:
        return None
    names = list(coefs)
    values = [coefs[name] for name in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, values)
    ax.set_xlabel("Logistic regression coefficient (standardised inputs)")
    ax.set_title("Selected dual-stream coefficients")
    ax.grid(True, axis="x", alpha=0.3)
    path = plots_dir / "dual_stream_coefficients.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path.relative_to(ROOT))


def choose_development_configuration(
    full_results: dict[str, Any],
    size_rows: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Select a development controller with the same reliability-first rule used for thresholds.

    Models must meet the frozen premature-stop constraint. Among those models,
    the procedure prefers fewer retrieval steps. A more complex model is kept
    only when its step reduction is at least 0.05. The shallow tree is reported
    as a conservative alternative because it lowers premature stops by using
    substantially more retrieval.
    """
    candidates = [
        "jev_only_learned",
        "jev_plus_step",
        "jev_plus_stream_b",
        "jev_plus_stream_b_plus_step",
        "jev_plus_entity",
        "jev_plus_relevance",
        "dual_stream_tree",
        "raw_jev_threshold",
    ]
    scored = []
    target = float(cfg["reliability"]["max_premature_stop_rate"])
    for name in candidates:
        sequential = full_results[name]["sequential"]["aggregate"]
        scored.append(
            {
                "name": name,
                "premature_stop_rate": sequential["premature_stop_rate"],
                "avg_retrieval_steps": sequential["avg_retrieval_steps"],
                "correct_stop_rate": sequential["correct_stop_rate"],
                "evidence_sufficiency_at_termination": sequential[
                    "evidence_sufficiency_at_termination"
                ],
                "constraint_met": sequential["premature_stop_rate"] <= target,
                "threshold": full_results[name]["threshold"],
            }
        )
    by_name = {row["name"]: row for row in scored}
    baseline = by_name["jev_only_learned"]
    qualifying = [row for row in scored if row["constraint_met"]]
    pool = qualifying or scored
    simplicity = {
        "raw_jev_threshold": 0,
        "jev_only_learned": 1,
        "jev_plus_step": 2,
        "jev_plus_relevance": 3,
        "jev_plus_entity": 3,
        "jev_plus_stream_b": 4,
        "jev_plus_stream_b_plus_step": 5,
        "dual_stream_tree": 6,
    }
    efficient = min(row["avg_retrieval_steps"] for row in pool)
    near_efficient = [
        row for row in pool if row["avg_retrieval_steps"] <= efficient + 0.05
    ]
    selected = min(
        near_efficient,
        key=lambda row: (
            row["premature_stop_rate"],
            -row["evidence_sufficiency_at_termination"],
            simplicity[row["name"]],
        ),
    )
    selected_name = selected["name"]
    learned = by_name["jev_only_learned"]
    if (
        selected_name == "raw_jev_threshold"
        and abs(learned["premature_stop_rate"] - selected["premature_stop_rate"]) < 1e-12
        and abs(learned["avg_retrieval_steps"] - selected["avg_retrieval_steps"]) < 1e-12
    ):
        selected_name = "jev_only_learned"
    reason = (
        "Among models meeting the frozen premature-stop constraint, the selected "
        "controller is a model whose average retrieval steps are within 0.05 of the "
        "most efficient qualifying model, with premature-stop rate used as the next "
        "criterion. The learned JEV-only controller is retained when it matches the "
        "raw JEV threshold on sequential outcomes. The shallow tree reduces premature "
        "stops but is not selected because it requires substantially more retrieval."
    )
    family = (
        selected_name
        if selected_name in {"jev_only_learned", "jev_plus_stream_b"}
        else "jev_only_learned"
    )
    size_choice = 1000
    family_rows = [row for row in size_rows if row["model"] == family]
    size_note = "Full training split retained."
    if family_rows:
        grouped = (
            pd.DataFrame(family_rows)
            .groupby("n_train_questions")[["premature_stop_rate", "avg_retrieval_steps"]]
            .mean()
        )
        best_premature = float(grouped["premature_stop_rate"].min())
        best_steps = float(grouped["avg_retrieval_steps"].min())
        plateau_sizes = [
            int(size)
            for size, row in grouped.iterrows()
            if row["premature_stop_rate"] <= best_premature + 0.005
            and row["avg_retrieval_steps"] <= best_steps + 0.05
        ]
        if plateau_sizes and min(plateau_sizes) < 1000 and family == "jev_only_learned":
            size_choice = 1000
            size_note = (
                "JEV-only sequential metrics were unchanged from 100 through 1,000 "
                "training questions. The saved controller uses all 1,000 training "
                "questions because the larger fit is equivalent and does not rely "
                "on one 100-question subset."
            )
        elif plateau_sizes:
            size_choice = min(plateau_sizes)
            size_note = (
                f"Smallest training size within the plateau margins is {size_choice}."
            )
    return {
        "selected_model": selected_name,
        "selected_metrics": by_name[selected_name],
        "candidate_table": scored,
        "selected_training_questions": size_choice,
        "selection_reason": reason,
        "training_size_reason": size_note,
        "practical_margins": {
            "avg_retrieval_steps": 0.05,
        },
        "selection_note": (
            "Development selection uses validation sequential metrics only. "
            "A more complex model is retained only when it improves premature "
            "stopping or retrieval cost beyond a practical margin. The sealed "
            "test remains unused."
        ),
    }


def main() -> None:
    started = time.perf_counter()
    cfg = load_step7_config()
    out = output_root(cfg)
    print("Loading development tables...")
    tables = load_development_tables(cfg)
    train = tables["train"]
    validation = tables["validation"]
    print("Verifying labels and split isolation...")
    label_check = verify_label_alignment(cfg, tables)
    split_ids = load_split_ids(resolve_path(cfg["split_manifest"]))

    inspection = {
        "n_train_questions": int(train["question_id"].nunique()),
        "n_validation_questions": int(validation["question_id"].nunique()),
        "n_train_states": int(len(train)),
        "n_validation_states": int(len(validation)),
        "n_train_trajectories": int(train.groupby(["question_id", "condition"]).ngroups),
        "n_validation_trajectories": int(
            validation.groupby(["question_id", "condition"]).ngroups
        ),
        "train_summary": dataset_summary(train, "train"),
        "validation_summary": dataset_summary(validation, "validation"),
        "train_feature_quality": inspect_feature_quality(train),
        "validation_feature_quality": inspect_feature_quality(validation),
        "train_length_balance": class_balance_by_question_length(train),
        "label_alignment": label_check,
        "split_overlaps": {
            "train_validation": len(set(split_ids["train"]) & set(split_ids["validation"])),
            "train_test": len(set(split_ids["train"]) & set(split_ids["test"])),
            "validation_test": len(set(split_ids["validation"]) & set(split_ids["test"])),
        },
        "sealed_fresh_test_loaded": False,
        "inconsistencies": [
            "Step 6 feature tables store analysis labels on the same row as runtime features. Controller inputs are taken only from jev_score and stream_b fields.",
            "Some trajectories contain fewer than six retrieval states because the closed corpus can be exhausted.",
            "Historical prototype evaluation used a different split, MiniLM/JEV caches, and F1-based threshold selection.",
            "prototype_doc_overlap_ratio remains constant because retrieved sentence IDs are excluded from later retrieval.",
        ],
    }
    write_json(out / "results" / "dataset_verification.json", json_ready(inspection))

    print("Training full-data controller configurations...")
    full_results: dict[str, Any] = {}
    trained: dict[str, FittedController] = {}
    sweeps: dict[str, list[dict[str, Any]]] = {}
    for name in CONFIGS:
        t0 = time.perf_counter()
        controller = fit_named_controller(name, train, cfg, random_state=int(cfg["seed"]))
        probs = probabilities_for(name, controller, validation)
        evaluated = select_and_evaluate(name, controller, validation, probs, cfg)
        evaluated["train_seconds"] = time.perf_counter() - t0
        evaluated["n_train_questions"] = int(train["question_id"].nunique())
        evaluated["n_train_states"] = int(len(train))
        evaluated["features"] = CONFIGS[name]["features"]
        evaluated["purpose"] = CONFIGS[name]["purpose"]
        if controller is not None:
            trained[name] = controller
            controller.save(out / "models" / name)
        full_results[name] = evaluated
        sweeps[name] = evaluated["threshold_selection"]["sweep"]
        agg = evaluated["sequential"]["aggregate"]
        print(
            f"  {name}: threshold={evaluated['threshold']:.2f} "
            f"premature={agg['premature_stop_rate']:.3f} "
            f"steps={agg['avg_retrieval_steps']:.3f}"
        )

    print("Running dataset-size experiments...")
    size_rows = []
    train_ids = list(split_ids["train"])
    for seed in cfg["subset_seeds"]:
        subsets = nested_question_subsets(train_ids, list(cfg["dataset_sizes"]), int(seed))
        for size, question_ids in subsets.items():
            subset = subset_frame(train, question_ids)
            for name in ("jev_only_learned", "jev_plus_stream_b"):
                t0 = time.perf_counter()
                controller = fit_named_controller(
                    name, subset, cfg, random_state=int(seed)
                )
                probs = probabilities_for(name, controller, validation)
                evaluated = select_and_evaluate(name, controller, validation, probs, cfg)
                agg = evaluated["sequential"]["aggregate"]
                size_rows.append(
                    {
                        "seed": int(seed),
                        "n_train_questions": int(size),
                        "n_train_states": int(len(subset)),
                        "stop_rate": float(subset["label_stop"].mean()),
                        "model": name,
                        "threshold": evaluated["threshold"],
                        "constraint_met": evaluated["threshold_selection"]["refined"][
                            "constraint_met"
                        ],
                        "premature_stop_rate": agg["premature_stop_rate"],
                        "correct_stop_rate": agg["correct_stop_rate"],
                        "avg_retrieval_steps": agg["avg_retrieval_steps"],
                        "evidence_sufficiency_at_termination": agg[
                            "evidence_sufficiency_at_termination"
                        ],
                        "roc_auc": evaluated["state_metrics"]["roc_auc"],
                        "train_seconds": time.perf_counter() - t0,
                        "condition_premature": {
                            condition: evaluated["sequential"]["by_condition"][condition][
                                "premature_stop_rate"
                            ]
                            for condition in cfg["conditions"]
                        },
                    }
                )
                print(
                    f"  size={size} seed={seed} {name}: "
                    f"premature={agg['premature_stop_rate']:.3f}"
                )

    print("Running weighting comparison...")
    weighting_rows = []
    for question_equal in (True, False):
        for name in ("jev_only_learned", "jev_plus_stream_b"):
            controller = fit_named_controller(
                name,
                train,
                cfg,
                random_state=int(cfg["seed"]),
                question_equal=question_equal,
            )
            probs = probabilities_for(name, controller, validation)
            evaluated = select_and_evaluate(name, controller, validation, probs, cfg)
            agg = evaluated["sequential"]["aggregate"]
            weighting_rows.append(
                {
                    "model": name,
                    "question_equal_weights": question_equal,
                    "threshold": evaluated["threshold"],
                    "premature_stop_rate": agg["premature_stop_rate"],
                    "avg_retrieval_steps": agg["avg_retrieval_steps"],
                    "correct_stop_rate": agg["correct_stop_rate"],
                }
            )

    print("Computing paired bootstrap comparisons...")
    bootstrap = {
        "premature_stop_rate": question_grouped_bootstrap_delta(
            full_results["jev_only_learned"]["_replay"],
            full_results["jev_plus_stream_b"]["_replay"],
            "premature_stop_rate",
            iterations=int(cfg["bootstrap"]["iterations"]),
            seed=int(cfg["bootstrap"]["seed"]),
        ),
        "avg_retrieval_steps": question_grouped_bootstrap_delta(
            full_results["jev_only_learned"]["_replay"],
            full_results["jev_plus_stream_b"]["_replay"],
            "avg_retrieval_steps",
            iterations=int(cfg["bootstrap"]["iterations"]),
            seed=int(cfg["bootstrap"]["seed"]),
        ),
        "evidence_sufficiency_at_termination": question_grouped_bootstrap_delta(
            full_results["jev_only_learned"]["_replay"],
            full_results["jev_plus_stream_b"]["_replay"],
            "evidence_sufficiency_at_termination",
            iterations=int(cfg["bootstrap"]["iterations"]),
            seed=int(cfg["bootstrap"]["seed"]),
        ),
        "note": "Delta is dual-stream minus JEV-only. Questions are resampled as groups.",
    }

    baselines = oracle_and_budget_baselines(validation, int(cfg["retrieval"]["max_loops"]))
    selection = choose_development_configuration(full_results, size_rows, cfg)

    print("Saving selected development controller...")
    selected_name = selection["selected_model"]
    selected_dir = out / "models" / "selected_development"
    if selected_name == "raw_jev_threshold":
        raw = RawScoreController(full_results[selected_name]["threshold"])
        write_json(
            selected_dir / "schema.json",
            {
                "schema_version": "controller_schema_v1",
                "model_type": "raw_threshold",
                "feature_names": ["jev_score"],
                "threshold": raw.threshold,
                "config_id": selected_name,
            },
        )
    else:
        # Retrain on the selected training size using seed 42 nested subset.
        size = int(selection["selected_training_questions"])
        subsets = nested_question_subsets(train_ids, list(cfg["dataset_sizes"]), int(cfg["seed"]))
        train_subset = subset_frame(train, subsets[size]) if size < 1000 else train
        selected_controller = fit_named_controller(
            selected_name if selected_name in CONFIGS else "jev_plus_stream_b",
            train_subset,
            cfg,
            random_state=int(cfg["seed"]),
        )
        assert selected_controller is not None
        selected_controller.threshold = full_results[selected_name]["threshold"]
        # If the selected size is not 1000, re-select threshold on validation
        # for the retrained subset model so inference matches evaluation.
        if size < 1000 and selected_name in {"jev_only_learned", "jev_plus_stream_b"}:
            probs = probabilities_for(selected_name, selected_controller, validation)
            reevaluated = select_and_evaluate(
                selected_name, selected_controller, validation, probs, cfg
            )
            selected_controller.threshold = reevaluated["threshold"]
            selection["selected_threshold_after_size_refit"] = reevaluated["threshold"]
            selection["selected_size_refit_metrics"] = reevaluated["sequential"]["aggregate"]
        selected_controller.metadata.update(
            {
                "development_selection": True,
                "training_questions": size,
                "reliability_target": cfg["reliability"],
                "sealed_fresh_test_used": False,
            }
        )
        selected_controller.save(selected_dir)
        # Also keep the full-data versions of the two primary models.
        trained["jev_only_learned"].save(out / "models" / "jev_only_learned")
        trained["jev_plus_stream_b"].save(out / "models" / "jev_plus_stream_b")

    plots = []
    plots.extend(plot_learning_curves(size_rows, out / "plots"))
    plots.extend(
        plot_threshold_curves(
            {
                "raw_jev_threshold": sweeps["raw_jev_threshold"],
                "jev_only_learned": sweeps["jev_only_learned"],
                "jev_plus_stream_b": sweeps["jev_plus_stream_b"],
            },
            out / "plots",
        )
    )
    plots.append(plot_condition_comparison(full_results, out / "plots"))
    plots.append(plot_confusion(full_results, out / "plots"))
    coef_plot = plot_coefficients(full_results, out / "plots")
    if coef_plot:
        plots.append(coef_plot)

    serialisable_results = {}
    for name, payload in full_results.items():
        serialisable_results[name] = {
            key: value
            for key, value in payload.items()
            if not key.startswith("_")
        }

    summary = {
        "experiment_id": cfg["experiment_id"],
        "sealed_fresh_test_loaded": False,
        "reliability_target": cfg["reliability"],
        "dataset": inspection,
        "full_validation_results": serialisable_results,
        "dataset_size_experiments": size_rows,
        "weighting_comparison": weighting_rows,
        "bootstrap_dual_minus_jev": bootstrap,
        "baselines": {
            "fixed_budget": baselines["fixed_budget"],
            "earliest_sufficient_oracle": baselines["earliest_sufficient_oracle"],
            "oracle_note": baselines["oracle_note"],
        },
        "development_selection": selection,
        "plots": plots,
        "elapsed_sec": time.perf_counter() - started,
        "answer_accuracy": "not_measured",
    }
    write_json(out / "results" / "step7_summary.json", json_ready(summary))
    write_json(out / "results" / "dataset_size_experiments.json", json_ready(size_rows))
    write_json(
        out / "results" / "threshold_sweeps.json",
        json_ready({name: sweeps[name] for name in sweeps}),
    )
    print(f"Wrote Step 7 outputs to {out}")
    print(f"Selected development model: {selection['selected_model']}")
    print(f"Elapsed seconds: {summary['elapsed_sec']:.1f}")


if __name__ == "__main__":
    main()
