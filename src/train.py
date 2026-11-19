"""train.py — Train and validate the Dual-Stream stopping classifier.

TRAINING PROCEDURE
------------------
1. Load enriched trajectories (with stream_a and stream_b fields).
2. Build a feature matrix X and label vector y from train-split steps.
3. Fit a Logistic Regression classifier (or HistGradientBoosting if configured).
4. Sweep decision thresholds on the validation split to maximise STOP-class F1.
5. Save the fitted classifier + threshold to outputs/models/.

CLASS IMBALANCE NOTE
--------------------
Most retrieval steps are labelled CONTINUE (evidence not yet sufficient).
The classifier uses class_weight="balanced" to compensate.
Report class distribution in all findings.

GROUP-SPLIT INTEGRITY
---------------------
All steps from a single question belong to the same split.
This prevents the model from memorising question-specific patterns.
The splitting is enforced by the data loader (splits.json).

INTEGRITY RULES
---------------
- Never include gold supporting facts as features.
- Never evaluate on test data to choose thresholds.
- Never train on val or test questions.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from src.stopping_controller import DualStreamController
from src.trajectory_features import FEATURE_NAMES, build_feature_vector


# ---------------------------------------------------------------------------
# Feature / label extraction from enriched trajectories
# ---------------------------------------------------------------------------
def build_dataset(
    trajectories: list[dict[str, Any]],
    question_ids: set[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (X, y, qids) arrays from trajectories for a given question split.

    Args:
        trajectories: List of trajectory dicts (with stream_a and stream_b).
        question_ids: IDs of questions belonging to the desired split.

    Returns:
        X: Feature matrix (n_steps × n_features).
        y: Label vector (1 = sufficient / STOP, 0 = not sufficient / CONTINUE).
        qids: Question ID per row (for group-based analysis).
    """
    X_rows: list[list[float]] = []
    y_vals: list[int] = []
    qids: list[str] = []

    for traj in trajectories:
        if traj["question_id"] not in question_ids:
            continue

        for step_dict in traj["steps"]:
            sa_score = step_dict.get("stream_a", {}).get("score", 0.5)
            sb_features = step_dict.get("stream_b", {})
            label = step_dict.get("label", {})

            # Skip steps that have no label information (e.g. failed trajectories).
            if "evidence_sufficient" not in label:
                continue

            fv = build_feature_vector(sa_score, sb_features)
            X_rows.append(fv)
            y_vals.append(1 if label["evidence_sufficient"] else 0)
            qids.append(traj["question_id"])

    if not X_rows:
        raise ValueError(
            "No training examples could be built.  Check that trajectories "
            "have stream_a and stream_b fields (run enrich_trajectories first)."
        )

    return np.array(X_rows), np.array(y_vals), qids


# ---------------------------------------------------------------------------
# Classifier training
# ---------------------------------------------------------------------------
def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str = "logistic_regression",
    class_weight: str = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
) -> Any:
    """Fit a classifier on training data.

    Args:
        X_train: Feature matrix.
        y_train: Label vector.
        model_type: "logistic_regression" | "gradient_boosting".
        class_weight: "balanced" or None.
        max_iter: Max iterations for logistic regression.
        random_state: Random seed.

    Returns:
        Fitted sklearn classifier.
    """
    print(f"\nTraining {model_type} on {len(X_train)} examples "
          f"(class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))})")

    if model_type == "gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(random_state=random_state)
        # HistGBT does not support class_weight, handle imbalance via sample weights.
        if class_weight == "balanced":
            class_counts = np.bincount(y_train)
            sample_weights = np.array(
                [len(y_train) / (2 * class_counts[c]) for c in y_train]
            )
            clf.fit(X_train, y_train, sample_weight=sample_weights)
        else:
            clf.fit(X_train, y_train)
    else:
        clf = LogisticRegression(
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=random_state,
            solver="lbfgs",
        )
        clf.fit(X_train, y_train)

    return clf


# ---------------------------------------------------------------------------
# Threshold selection on validation data
# ---------------------------------------------------------------------------
def select_threshold(
    clf,
    X_val: np.ndarray,
    y_val: np.ndarray,
    thresholds: list[float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Select the decision threshold that maximises STOP-class F1 on val data.

    Args:
        clf: Fitted classifier with predict_proba.
        X_val: Validation feature matrix.
        y_val: Validation labels.
        thresholds: Candidate thresholds.  Defaults to 0.05 … 0.95.

    Returns:
        (best_threshold, sweep_results_dict)
    """
    if thresholds is None:
        thresholds = [i / 20 for i in range(1, 20)]

    stop_idx = list(clf.classes_).index(1)
    proba = clf.predict_proba(X_val)[:, stop_idx]

    best_t = 0.5
    best_f1 = -1.0
    sweep: list[dict[str, float]] = []

    for t in thresholds:
        y_pred = (proba >= t).astype(int)
        # STOP-class F1 (class 1).
        f1 = f1_score(y_val, y_pred, pos_label=1, zero_division=0)
        premature = int(((y_pred == 1) & (y_val == 0)).sum())
        sweep.append({"threshold": t, "f1_stop": f1, "premature_n": premature})
        if f1 > best_f1:
            best_f1 = f1
            best_t = t

    print(f"Best threshold: {best_t:.2f}  (STOP-class F1={best_f1:.3f})")
    return best_t, {"best_threshold": best_t, "best_f1_stop": best_f1, "sweep": sweep}


# ---------------------------------------------------------------------------
# Main training pipeline
# ---------------------------------------------------------------------------
def run_training(
    trajectories: list[dict[str, Any]],
    train_ids: set[str],
    val_ids: set[str],
    model_type: str = "logistic_regression",
    class_weight: str = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
    output_dir: str | Path = "outputs/models",
    condition: str = "normal",
) -> DualStreamController:
    """Full training pipeline: build dataset, train, select threshold, save.

    Args:
        trajectories: Enriched trajectories (with stream_a and stream_b).
        train_ids: Question IDs in the training split.
        val_ids: Question IDs in the validation split.
        model_type: Classifier type.
        class_weight: Class weighting.
        max_iter: Max iterations.
        random_state: Random seed.
        output_dir: Directory to save the trained controller.
        condition: Retrieval condition name (used in output filename).

    Returns:
        Fitted DualStreamController.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build datasets.
    X_train, y_train, _ = build_dataset(trajectories, train_ids)
    X_val, y_val, _ = build_dataset(trajectories, val_ids)

    print(f"\nDataset sizes — train: {len(X_train)}  val: {len(X_val)}")
    print(f"Class distribution (train): {dict(zip(*np.unique(y_train, return_counts=True)))}")
    print(f"Class distribution (val):   {dict(zip(*np.unique(y_val, return_counts=True)))}")

    # Train.
    t0 = time.time()
    clf = train_classifier(
        X_train, y_train,
        model_type=model_type,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
    )
    train_time = time.time() - t0

    # Validate.
    best_threshold, sweep_info = select_threshold(clf, X_val, y_val)

    # Report on val set with best threshold.
    stop_idx = list(clf.classes_).index(1)
    val_proba = clf.predict_proba(X_val)[:, stop_idx]
    val_pred = (val_proba >= best_threshold).astype(int)
    print(f"\nValidation set report (threshold={best_threshold:.2f}):")
    print(classification_report(y_val, val_pred, target_names=["CONTINUE", "STOP"],
                                zero_division=0))

    # Save controller.
    controller = DualStreamController(
        classifier=clf,
        threshold=best_threshold,
        feature_names=FEATURE_NAMES,
    )
    model_path = output_dir / f"controller_{condition}_{model_type}.json"
    controller.save(model_path)

    # Save training metadata.
    meta = {
        "model_type": model_type,
        "condition": condition,
        "train_n_examples": int(len(X_train)),
        "val_n_examples": int(len(X_val)),
        "train_class_dist": {
            str(k): int(v)
            for k, v in zip(*np.unique(y_train, return_counts=True))
        },
        "val_class_dist": {
            str(k): int(v)
            for k, v in zip(*np.unique(y_val, return_counts=True))
        },
        "feature_names": FEATURE_NAMES,
        "best_threshold": best_threshold,
        "best_val_f1_stop": sweep_info["best_f1_stop"],
        "train_time_s": round(train_time, 3),
        "threshold_sweep": sweep_info["sweep"],
    }
    meta_path = output_dir / f"training_meta_{condition}_{model_type}.json"
    with meta_path.open("w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Training metadata saved to {meta_path}")

    return controller
