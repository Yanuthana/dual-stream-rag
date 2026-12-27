"""Step 7.1 controller architecture investigation and freeze.

The sealed fresh test is never loaded. Step 7 artifacts are preserved.
The model-selection procedure is read from the Step 7.1 config, which was
recorded before these validation outcomes were inspected.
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
from sklearn.model_selection import GroupKFold
from sklearn.tree import export_text

from src.controller_dataset import (
    labels_from_frame,
    load_development_tables,
    matrix_from_frame,
    question_equal_weights,
    verify_label_alignment,
)
from src.controller_diagnostics import (
    diagnose_controller,
    enrich_replay,
    fixed_k_replay,
    high_confidence_analysis,
    load_missing_fact_lookup,
    replay_with_policy,
    summarise_enriched,
    training_feature_ranges,
)
from src.controller_eval import (
    oracle_and_budget_baselines,
    replay_frame,
    sequential_metrics_for_threshold,
    state_classification_metrics,
)
from src.controller_features import (
    SELECTED_STREAM_B_FEATURES,
    ControllerStreamBExtractor,
    load_step7_1_config,
)
from src.controller_inference import load_policy, predict_stop
from src.controller_model import FittedController, fit_controller
from src.controller_operating_points import (
    dense_thresholds,
    fast_question_grouped_bootstrap_delta,
    match_cost_operating_point,
    pareto_front,
    point_from_summary,
    protocol_tables,
    select_reliability_operating_point,
)
from src.controller_rules import candidate_rule_specs, make_rule_controller
from src.development_trajectories import load_jsonl, load_split_ids, resolve_path, write_json
from src.stream_b_full_features import runtime_view

FEATURE_SETS = {
    "LR-A": ["jev_score"],
    "LR-A-Step": ["jev_score", "retrieval_step"],
    "LR-AB": ["jev_score", *SELECTED_STREAM_B_FEATURES],
    "LR-B": list(SELECTED_STREAM_B_FEATURES),
    "DT-A": ["jev_score"],
    "DT-A-Step": ["jev_score", "retrieval_step"],
    "DT-AB": ["jev_score", *SELECTED_STREAM_B_FEATURES],
    "DT-B": list(SELECTED_STREAM_B_FEATURES),
    "GB-A": ["jev_score"],
    "GB-AB": ["jev_score", *SELECTED_STREAM_B_FEATURES],
}

STEP7_NAME_MAP = {
    "LR-A": "jev_only_learned",
    "LR-A-Step": "jev_plus_step",
    "LR-AB": "jev_plus_stream_b",
    "LR-B": "stream_b_only",
    "DT-AB-step7": "dual_stream_tree",
}


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(child) for key, child in value.items()}
    if isinstance(value, list):
        return [json_ready(child) for child in value]
    if isinstance(value, tuple):
        return [json_ready(child) for child in value]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def output_root(cfg: dict[str, Any]) -> Path:
    path = resolve_path(cfg["outputs"]["root"])
    for child in ("results", "plots", "models"):
        (path / child).mkdir(parents=True, exist_ok=True)
    frozen = resolve_path(cfg["outputs"]["frozen_root"])
    frozen.mkdir(parents=True, exist_ok=True)
    return path


def fit_named(
    features: list[str],
    train_frame: pd.DataFrame,
    cfg: dict[str, Any],
    *,
    model_type: str,
    config_id: str,
    tree_max_depth: int = 3,
    tree_min_samples_leaf: int = 20,
    class_weight: str | None = "balanced",
) -> FittedController:
    weights = question_equal_weights(train_frame)
    return fit_controller(
        matrix_from_frame(train_frame, features),
        labels_from_frame(train_frame),
        features,
        model_type=model_type,
        scale=model_type == "logistic_regression",
        C=float(cfg["training"]["C"]),
        max_iter=int(cfg["training"]["max_iter"]),
        class_weight=class_weight,
        sample_weight=weights,
        random_state=int(cfg["seed"]),
        tree_max_depth=tree_max_depth,
        tree_min_samples_leaf=tree_min_samples_leaf,
        config_id=config_id,
        stream_b_features=[
            name for name in features if name not in {"jev_score", "retrieval_step"}
        ],
        metadata={
            "n_train_states": int(len(train_frame)),
            "n_train_questions": int(train_frame["question_id"].nunique()),
            "class_weight": class_weight,
            "tree_max_depth": tree_max_depth if model_type == "decision_tree" else None,
            "tree_min_samples_leaf": (
                tree_min_samples_leaf if model_type == "decision_tree" else None
            ),
        },
    )


def probabilities_for(controller: FittedController | None, frame: pd.DataFrame, features: list[str], raw: bool = False) -> np.ndarray:
    if raw:
        return frame["jev_score"].to_numpy(dtype=float)
    assert controller is not None
    return controller.predict_matrix(matrix_from_frame(frame, features))


def evaluate_probabilities(
    name: str,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
    max_loops: int,
) -> dict[str, Any]:
    replay = enrich_replay(replay_frame(frame, probabilities, threshold, max_loops))
    summary = summarise_enriched(replay)
    y_true = labels_from_frame(frame)
    state = state_classification_metrics(y_true, probabilities, threshold)
    return {
        "name": name,
        "threshold": float(threshold),
        "state_metrics": state,
        "sequential": summary,
        "replay": replay,
        "probabilities": probabilities,
    }


def sweep_probabilities(
    name: str,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    thresholds: list[float],
    max_loops: int,
) -> list[dict[str, Any]]:
    points = []
    unique_probs = sorted({round(float(value), 10) for value in probabilities})
    # Logistic scores are nearly unique per state. Sweeping every score is
    # unnecessary and expensive; trees have few leaf probabilities and can
    # keep them. Dense 0.01 thresholds already cover the operating range.
    extra = unique_probs if len(unique_probs) <= 64 else []
    grid = sorted(set(thresholds + extra + [0.0, 1.01]))
    for threshold in grid:
        evaluated = evaluate_probabilities(name, frame, probabilities, float(threshold), max_loops)
        points.append(
            point_from_summary(
                name,
                f"threshold:{threshold:.4f}",
                evaluated["sequential"],
                extra={"threshold": float(threshold), "kind": "probability"},
            )
        )
    return points


def sequential_from_threshold_choice(
    name: str,
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    points: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    choice = select_reliability_operating_point(
        points, float(cfg["reliability"]["max_premature_stop_rate"])
    )
    selected = choice["selected"] or choice["nearest"]
    threshold = float(selected["threshold"])
    evaluated = evaluate_probabilities(
        name, frame, probabilities, threshold, int(cfg["retrieval"]["max_loops"])
    )
    evaluated["operating_point_selection"] = choice
    evaluated["constraint_met"] = bool(choice["feasible"])
    return evaluated


def reproduce_step7(val: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    summary = json.loads(
        (resolve_path(cfg["step7_outputs"]) / "results" / "step7_summary.json").read_text()
    )
    models = {
        "raw_jev_threshold": None,
        "jev_only_learned": "models/jev_only_learned",
        "jev_plus_step": "models/jev_plus_step",
        "jev_plus_stream_b": "models/jev_plus_stream_b",
        "stream_b_only": "models/stream_b_only",
        "dual_stream_tree": "models/dual_stream_tree",
    }
    rows = []
    matches = True
    replays = {}
    for name, relative in models.items():
        saved = summary["full_validation_results"][name]
        threshold = float(saved["threshold"])
        if relative is None:
            probs = val["jev_score"].to_numpy(dtype=float)
        else:
            controller = FittedController.load(resolve_path(cfg["step7_outputs"]) / relative)
            probs = controller.predict_matrix(matrix_from_frame(val, controller.feature_names))
        evaluated = evaluate_probabilities(
            name, val, probs, threshold, int(cfg["retrieval"]["max_loops"])
        )
        saved_agg = saved["sequential"]["aggregate"]
        reproduced = evaluated["sequential"]["aggregate"]
        row_match = all(
            abs(reproduced[metric] - saved_agg[metric]) < 1e-12
            for metric in (
                "premature_stop_rate",
                "correct_stop_rate",
                "avg_retrieval_steps",
                "evidence_sufficiency_at_termination",
            )
        )
        matches = matches and row_match
        rows.append(
            {
                "name": name,
                "threshold": threshold,
                "match": row_match,
                "reproduced": {
                    "premature_stop_rate": reproduced["premature_stop_rate"],
                    "correct_stop_rate": reproduced["correct_stop_rate"],
                    "avg_retrieval_steps": reproduced["avg_retrieval_steps"],
                    "evidence_sufficiency_at_termination": reproduced[
                        "evidence_sufficiency_at_termination"
                    ],
                    "roc_auc": evaluated["state_metrics"]["roc_auc"],
                },
                "saved": {
                    "premature_stop_rate": saved_agg["premature_stop_rate"],
                    "correct_stop_rate": saved_agg["correct_stop_rate"],
                    "avg_retrieval_steps": saved_agg["avg_retrieval_steps"],
                    "evidence_sufficiency_at_termination": saved_agg[
                        "evidence_sufficiency_at_termination"
                    ],
                    "roc_auc": saved["state_metrics"]["roc_auc"],
                },
            }
        )
        replays[name] = evaluated
    if not matches:
        raise RuntimeError("Step 7 reproduction failed; investigate discrepancies before continuing.")
    return {"all_match": True, "rows": rows, "replays": replays, "saved_summary_id": summary["experiment_id"]}


def tree_cv_select(
    train: pd.DataFrame,
    features: list[str],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    search = cfg["tree_search"]
    groups = train["question_id"].to_numpy()
    splitter = GroupKFold(n_splits=int(search["cv_folds"]))
    candidates = []
    max_loops = int(cfg["retrieval"]["max_loops"])
    target = float(cfg["reliability"]["max_premature_stop_rate"])
    thresholds = dense_thresholds(0.10, 0.95, 0.05)
    for max_depth in search["max_depth"]:
        for min_leaf in search["min_samples_leaf"]:
            for class_weight in search["class_weight"]:
                fold_rows = []
                for fold, (train_idx, held_idx) in enumerate(
                    splitter.split(train, groups=groups)
                ):
                    fold_train = train.iloc[train_idx]
                    fold_held = train.iloc[held_idx]
                    controller = fit_named(
                        features,
                        fold_train,
                        cfg,
                        model_type="decision_tree",
                        config_id="cv_tree",
                        tree_max_depth=int(max_depth),
                        tree_min_samples_leaf=int(min_leaf),
                        class_weight=class_weight,
                    )
                    probs = controller.predict_matrix(matrix_from_frame(fold_held, features))
                    points = []
                    for threshold in thresholds:
                        evaluated = evaluate_probabilities(
                            "cv", fold_held, probs, float(threshold), max_loops
                        )
                        agg = evaluated["sequential"]["aggregate"]
                        points.append(
                            {
                                "threshold": float(threshold),
                                "premature_stop_rate": agg["premature_stop_rate"],
                                "avg_retrieval_steps": agg["avg_retrieval_steps"],
                                "evidence_sufficiency_at_termination": agg[
                                    "evidence_sufficiency_at_termination"
                                ],
                                "correct_stop_rate": agg["correct_stop_rate"],
                            }
                        )
                    chosen = select_reliability_operating_point(points, target)
                    selected = chosen["selected"] or chosen["nearest"]
                    fold_rows.append(
                        {
                            "fold": fold,
                            "constraint_met": chosen["feasible"],
                            **selected,
                        }
                    )
                mean_premature = float(np.mean([row["premature_stop_rate"] for row in fold_rows]))
                mean_steps = float(np.mean([row["avg_retrieval_steps"] for row in fold_rows]))
                mean_suff = float(
                    np.mean([row["evidence_sufficiency_at_termination"] for row in fold_rows])
                )
                candidates.append(
                    {
                        "max_depth": int(max_depth),
                        "min_samples_leaf": int(min_leaf),
                        "class_weight": class_weight,
                        "cv_premature_stop_rate": mean_premature,
                        "cv_avg_retrieval_steps": mean_steps,
                        "cv_sufficiency": mean_suff,
                        "cv_constraint_met": mean_premature <= target,
                        "folds": fold_rows,
                    }
                )
    qualifying = [row for row in candidates if row["cv_constraint_met"]]
    pool = qualifying or candidates
    selected = min(
        pool,
        key=lambda row: (
            row["cv_avg_retrieval_steps"] if qualifying else row["cv_premature_stop_rate"],
            row["cv_premature_stop_rate"],
            -row["cv_sufficiency"],
            row["max_depth"],
            -row["min_samples_leaf"],
        ),
    )
    return {
        "selected": {
            "max_depth": selected["max_depth"],
            "min_samples_leaf": selected["min_samples_leaf"],
            "class_weight": selected["class_weight"],
            "cv_premature_stop_rate": selected["cv_premature_stop_rate"],
            "cv_avg_retrieval_steps": selected["cv_avg_retrieval_steps"],
            "cv_sufficiency": selected["cv_sufficiency"],
            "cv_constraint_met": selected["cv_constraint_met"],
        },
        "candidates": [
            {key: value for key, value in row.items() if key != "folds"}
            for row in candidates
        ],
        "note": (
            "Hyperparameters were selected by question-grouped CV on the training "
            "split using sequential stopping. The stopping threshold of the final "
            "refit is selected on validation and is therefore development-biased."
        ),
    }


def evaluate_rule_spec(
    spec: dict[str, Any],
    frame: pd.DataFrame,
    max_loops: int,
) -> dict[str, Any]:
    controller = make_rule_controller(spec)

    def policy(state, history):
        return controller.decide(state, history)

    replay = replay_with_policy(frame, policy, max_loops)
    summary = summarise_enriched(replay)
    return {
        "spec": spec,
        "replay": replay,
        "sequential": summary,
        "point": point_from_summary(
            spec["config_id"],
            spec["config_id"],
            summary,
            extra={
                "kind": "rule",
                "family": spec["family"],
                "strategy": spec["strategy"],
                "uses_stream_b": spec["uses_stream_b"],
                "params": spec["params"],
            },
        ),
    }


def measure_runtime(
    controllers: dict[str, Any],
    val: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    repeats = int(cfg["runtime"]["repeats"])
    warmup = int(cfg["runtime"]["warmup"])
    sample = val.iloc[0]
    stream_b = {name: float(sample[name]) for name in SELECTED_STREAM_B_FEATURES}
    results = {}
    for name, controller in controllers.items():
        latencies = []
        for index in range(warmup + repeats):
            t0 = time.perf_counter()
            if hasattr(controller, "decide"):
                controller.decide(
                    {
                        "jev_score": float(sample["jev_score"]),
                        "retrieval_step": int(sample["step"]),
                        "stream_b_features": stream_b,
                    },
                    [],
                )
            elif hasattr(controller, "predict_stop"):
                controller.predict_stop(float(sample["jev_score"]), stream_b, int(sample["step"]))
            elapsed = (time.perf_counter() - t0) * 1000.0
            if index >= warmup:
                latencies.append(elapsed)
        arr = np.asarray(latencies, dtype=float)
        results[name] = {
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "n": int(len(arr)),
        }

    extractor = ControllerStreamBExtractor()
    traj_path = resolve_path(cfg["trajectory_root"]) / "validation" / "normal" / "trajectories.jsonl"
    trajectories = load_jsonl(traj_path)[: int(cfg["runtime"]["stream_b_sample_trajectories"])]
    extract_latencies = []
    for trajectory in trajectories:
        runtime = runtime_view(trajectory)
        extractor.reset(runtime["question"])
        t0 = time.perf_counter()
        extractor.extract_runtime_steps(runtime)
        extract_latencies.append((time.perf_counter() - t0) * 1000.0 / max(len(runtime["steps"]), 1))
    extract_arr = np.asarray(extract_latencies, dtype=float)
    results["stream_b_feature_extraction_per_step"] = {
        "mean_ms": float(extract_arr.mean()),
        "median_ms": float(np.median(extract_arr)),
        "p95_ms": float(np.percentile(extract_arr, 95)),
        "n_trajectories": int(len(extract_arr)),
        "note": "Includes spaCy linguistic processing used by the selected Stream B features.",
    }
    return results


def model_size_bytes(directory: Path) -> int:
    if not directory.exists():
        return 0
    return int(sum(path.stat().st_size for path in directory.rglob("*") if path.is_file()))


def choose_final_configuration(
    architecture_results: dict[str, Any],
    rule_results: dict[str, Any],
    protocol: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    target = float(cfg["selection"]["primary_reliability_target"])
    margins = cfg["selection"]["margins"]
    protocol_a = protocol["protocol_a_equivalent_reliability"]

    def selected_point(name: str) -> dict[str, Any] | None:
        block = protocol_a.get(name, {}).get(f"{target:.2f}")
        if not block:
            return None
        return block.get("selected") or block.get("nearest")

    jev_only_names = [
        name
        for name in architecture_results
        if name in {"Raw-JEV", "LR-A", "DT-A", "GB-A", "LR-A-Step", "DT-A-Step"}
    ]
    dual_names = [
        name
        for name in list(architecture_results) + list(rule_results.get("family_best", {}))
        if name in {"LR-AB", "DT-AB", "GB-AB"} or str(name).startswith("rule_dual")
    ]
    # Family-best dual-stream rules are stored separately.
    candidates = []
    for name in architecture_results:
        point = selected_point(name)
        if point is None:
            continue
        family = "dual_stream" if name in {"LR-AB", "DT-AB", "GB-AB", "LR-B", "DT-B"} else "jev_only"
        if name in {"LR-B", "DT-B"}:
            family = "stream_b_only"
        candidates.append({"name": name, "family": family, "point": point, "source": "architecture"})
    for family_name, payload in rule_results.get("family_best", {}).items():
        point = payload["point"]
        family = "dual_stream" if payload["uses_stream_b"] else "jev_only"
        candidates.append(
            {
                "name": family_name,
                "family": family,
                "point": point,
                "source": "rule",
                "spec": payload["spec"],
            }
        )

    def rank_key(item: dict[str, Any]) -> tuple:
        point = item["point"]
        feasible = point["premature_stop_rate"] <= target + 1e-12
        return (
            0 if feasible else 1,
            point["avg_retrieval_steps"] if feasible else point["premature_stop_rate"],
            point["premature_stop_rate"],
            -point["evidence_sufficiency_at_termination"],
        )

    jev_pool = [item for item in candidates if item["family"] == "jev_only"]
    dual_pool = [item for item in candidates if item["family"] == "dual_stream"]
    strongest_jev = min(jev_pool, key=rank_key)
    strongest_dual = min(dual_pool, key=rank_key)

    def equivalent_architecture_gain(dual_name: str, jev_name: str) -> dict[str, Any]:
        dual_point = selected_point(dual_name)
        jev_point = selected_point(jev_name)
        if dual_point is None or jev_point is None:
            return {"comparable": False}
        premature_gain = jev_point["premature_stop_rate"] - dual_point["premature_stop_rate"]
        step_gain = jev_point["avg_retrieval_steps"] - dual_point["avg_retrieval_steps"]
        suff_gain = (
            dual_point["evidence_sufficiency_at_termination"]
            - jev_point["evidence_sufficiency_at_termination"]
        )
        dual_worst = (dual_point.get("worst_condition") or {}).get("premature_stop_rate")
        jev_worst = (jev_point.get("worst_condition") or {}).get("premature_stop_rate")
        worst_regression = None
        if dual_worst is not None and jev_worst is not None:
            worst_regression = dual_worst - jev_worst
        # A reliability gain obtained only by retrieving longer is not treated as
        # a Stream B improvement. Matched-cost evidence is applied after this
        # first screen in the freeze correction if needed.
        meaningful = (
            dual_point["premature_stop_rate"] <= target + 1e-12
            and not dual_point.get("rarely_issues_stop")
            and step_gain >= float(margins["avg_retrieval_steps"])
            and premature_gain >= -float(margins["premature_stop_rate"])
            and (
                worst_regression is None
                or worst_regression <= float(margins["worst_condition_premature_stop_rate"])
            )
        )
        return {
            "comparable": True,
            "dual": dual_name,
            "jev_only": jev_name,
            "premature_gain": premature_gain,
            "step_gain": step_gain,
            "sufficiency_gain": suff_gain,
            "worst_condition_regression": worst_regression,
            "meaningful": meaningful,
            "dual_point": dual_point,
            "jev_point": jev_point,
        }

    architecture_gains = [
        equivalent_architecture_gain("LR-AB", "LR-A"),
        equivalent_architecture_gain("DT-AB", "DT-A"),
        equivalent_architecture_gain("GB-AB", "GB-A"),
        equivalent_architecture_gain("DT-AB", "DT-A-Step"),
    ]
    meaningful_any = any(item.get("meaningful") for item in architecture_gains)
    mixed = any(
        item.get("comparable")
        and (
            (item.get("premature_gain") or 0) > 0
            or (item.get("step_gain") or 0) > 0
            or (item.get("sufficiency_gain") or 0) > 0
        )
        for item in architecture_gains
    )

    if meaningful_any:
        scenario = "A"
        proposed = strongest_dual
        default_policy = "proposed_dual_stream"
        reason = (
            "A dual-stream controller improved the reliability-efficiency trade-off "
            "beyond the equivalent JEV-only architecture by the frozen margins."
        )
    elif mixed:
        scenario = "B"
        proposed = strongest_dual
        default_choice = min([strongest_dual, strongest_jev], key=rank_key)
        default_policy = (
            "proposed_dual_stream"
            if default_choice["name"] == strongest_dual["name"]
            else "jev_only_baseline"
        )
        reason = (
            "Dual-stream controllers changed some outcomes without meeting the "
            "frozen definition of a meaningful reliability-efficiency improvement. "
            "The default demonstration policy is the more reliable and efficient "
            "supported configuration."
        )
    else:
        scenario = "C"
        proposed = strongest_dual
        default_choice = min([strongest_dual, strongest_jev], key=rank_key)
        default_policy = (
            "proposed_dual_stream"
            if default_choice["name"] == strongest_dual["name"]
            else "jev_only_baseline"
        )
        reason = (
            "No dual-stream controller demonstrated a meaningful advantage over "
            "the equivalent JEV-only approaches. The strongest dual-stream "
            "candidate is retained as the proposed research configuration, and "
            "the strongest JEV-only configuration is retained as the reference."
        )

    return {
        "scenario": scenario,
        "reason": reason,
        "proposed": proposed,
        "jev_only_reference": strongest_jev,
        "default_policy": default_policy,
        "architecture_gains": architecture_gains,
        "primary_reliability_target": target,
        "margins": margins,
        "selection_procedure_frozen_before_results": True,
        "candidates": [
            {
                "name": item["name"],
                "family": item["family"],
                "source": item["source"],
                "premature_stop_rate": item["point"]["premature_stop_rate"],
                "avg_retrieval_steps": item["point"]["avg_retrieval_steps"],
                "evidence_sufficiency_at_termination": item["point"][
                    "evidence_sufficiency_at_termination"
                ],
            }
            for item in sorted(candidates, key=rank_key)
        ],
    }


def plot_bar(values: dict[str, float], title: str, ylabel: str, path: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.8))
    names = list(values)
    ax.bar(names, [values[name] for name in names])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return str(path.relative_to(ROOT))


def make_plots(
    architecture_results: dict[str, Any],
    protocol: dict[str, Any],
    diagnosis: dict[str, Any],
    high_conf: dict[str, Any],
    runtime: dict[str, Any],
    tree_text: str | None,
    plots_dir: Path,
    cfg: dict[str, Any],
) -> list[str]:
    paths = []
    target = f"{float(cfg['selection']['primary_reliability_target']):.2f}"
    premature = {}
    steps = {}
    for name, payload in architecture_results.items():
        point = protocol["protocol_a_equivalent_reliability"][name][target]
        selected = point.get("selected") or point.get("nearest")
        premature[name] = selected["premature_stop_rate"]
        steps[name] = selected["avg_retrieval_steps"]
    paths.append(
        plot_bar(
            premature,
            "Controller architecture vs premature-stop rate",
            "Premature-stop rate",
            plots_dir / "architecture_vs_premature_stop_rate.png",
        )
    )
    paths.append(
        plot_bar(
            steps,
            "Controller architecture vs average retrieval steps",
            "Average retrieval steps",
            plots_dir / "architecture_vs_avg_retrieval_steps.png",
        )
    )

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for name, points in protocol.get("_sweeps", {}).items():
        if name not in {"Raw-JEV", "LR-A", "LR-AB", "DT-A", "DT-AB", "GB-A", "GB-AB"}:
            continue
        ax.scatter(
            [point["avg_retrieval_steps"] for point in points],
            [point["premature_stop_rate"] for point in points],
            s=12,
            alpha=0.7,
            label=name,
        )
    ax.set_xlabel("Average retrieval steps")
    ax.set_ylabel("Premature-stop rate")
    ax.set_title("Reliability-efficiency Pareto scatter")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = plots_dir / "reliability_efficiency_pareto.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    cost_names = ["LR-A", "LR-AB", "DT-A", "DT-AB"]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(cfg["operating_points"]["cost_targets"]))
    width = 0.18
    for offset, name in enumerate(cost_names):
        values = []
        for target_cost in cfg["operating_points"]["cost_targets"]:
            block = protocol["protocol_b_equivalent_cost"][name][f"{target_cost:.1f}"]
            selected = block.get("selected")
            values.append(None if selected is None else selected["premature_stop_rate"])
        ax.bar(x + (offset - 1.5) * width, [0 if v is None else v for v in values], width, label=name)
    ax.set_xticks(x, [str(value) for value in cfg["operating_points"]["cost_targets"]])
    ax.set_xlabel("Target average retrieval steps")
    ax.set_ylabel("Premature-stop rate")
    ax.set_title("Equivalent retrieval-cost comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    path = plots_dir / "equivalent_retrieval_cost.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(8, 5))
    rel_targets = cfg["reliability"]["sensitivity_targets"]
    x = np.arange(len(rel_targets))
    for offset, name in enumerate(cost_names):
        values = []
        for rel in rel_targets:
            block = protocol["protocol_a_equivalent_reliability"][name][f"{rel:.2f}"]
            selected = block.get("selected")
            values.append(np.nan if selected is None else selected["avg_retrieval_steps"])
        ax.plot(x, values, marker="o", label=name)
    ax.set_xticks(x, [f"{int(rel*100)}%" for rel in rel_targets])
    ax.set_xlabel("Premature-stop constraint")
    ax.set_ylabel("Average retrieval steps")
    ax.set_title("Equivalent premature-stop-rate comparison")
    ax.legend()
    ax.grid(True, alpha=0.3)
    path = plots_dir / "equivalent_premature_stop_rate.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    for metric, title, filename in [
        ("premature_stop_rate", "Threshold vs premature-stop rate", "threshold_vs_premature_stop_rate"),
        (
            "evidence_sufficiency_at_termination",
            "Threshold vs evidence sufficiency at termination",
            "threshold_vs_sufficiency",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name in ["Raw-JEV", "LR-A", "LR-AB", "DT-A", "DT-AB"]:
            points = [
                point
                for point in protocol.get("_sweeps", {}).get(name, [])
                if point.get("threshold") is not None and 0.1 <= point["threshold"] <= 0.95
            ]
            points = sorted(points, key=lambda point: point["threshold"])
            ax.plot(
                [point["threshold"] for point in points],
                [point[metric] for point in points],
                label=name,
            )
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

    fig, ax = plt.subplots(figsize=(9, 5))
    conditions = cfg["conditions"]
    x = np.arange(len(conditions))
    width = 0.18
    for offset, name in enumerate(cost_names):
        point = protocol["protocol_a_equivalent_reliability"][name][target]
        selected = point.get("selected") or point.get("nearest")
        values = [
            selected["by_condition"][condition]["premature_stop_rate"]
            for condition in conditions
        ]
        ax.bar(x + (offset - 1.5) * width, values, width, label=name)
    ax.set_xticks(x, conditions)
    ax.set_ylabel("Premature-stop rate")
    ax.set_title("Condition-specific robustness comparison")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    path = plots_dir / "condition_robustness.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    names = list(diagnosis)
    rec = [diagnosis[name]["recoverable_n"] for name in names]
    unrec = [diagnosis[name]["unrecoverable_n"] for name in names]
    ax.bar(names, rec, label="Recoverable")
    ax.bar(names, unrec, bottom=rec, label="Unrecoverable within budget")
    ax.set_ylabel("Premature-stop count")
    ax.set_title("Recoverable versus unrecoverable premature stops")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    path = plots_dir / "recoverable_vs_unrecoverable.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bins = high_conf["jev_confidence_bins"]
    labels = [f"{row['left']:.1f}-{row['right']:.1f}" for row in bins]
    ax.bar(labels, [row["sufficient_rate"] for row in bins])
    ax.set_ylabel("Supporting-fact sufficiency rate")
    ax.set_xlabel("JEV score bin")
    ax.set_title("JEV confidence versus evidence sufficiency")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = plots_dir / "jev_confidence_sufficiency.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    runtime_names = [name for name in runtime if name != "stream_b_feature_extraction_per_step"]
    ax.bar(runtime_names, [runtime[name]["median_ms"] for name in runtime_names])
    ax.set_ylabel("Median latency (ms)")
    ax.set_title("Controller inference latency")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    path = plots_dir / "controller_latency.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    paths.append(str(path.relative_to(ROOT)))

    if tree_text:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.axis("off")
        ax.set_title("Selected dual-stream decision tree")
        ax.text(0.01, 0.99, tree_text, va="top", family="monospace", fontsize=8)
        path = plots_dir / "decision_tree_paths.png"
        fig.tight_layout()
        fig.savefig(path, dpi=140)
        plt.close(fig)
        paths.append(str(path.relative_to(ROOT)))
    return paths


def freeze_policy(
    *,
    frozen_root: Path,
    policy_name: str,
    source_name: str,
    architecture_results: dict[str, Any],
    trained: dict[str, FittedController],
    rule_results: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    directory = frozen_root / policy_name
    directory.mkdir(parents=True, exist_ok=True)
    if source_name in trained:
        controller = trained[source_name]
        point = architecture_results[source_name]
        controller.threshold = float(point["threshold"])
        controller.config_id = source_name
        controller.save(directory)
        kind = controller.model_type
        return {
            "policy_name": policy_name,
            "controller_id": source_name,
            "kind": kind,
            "artifact_dir": str(directory.relative_to(ROOT)),
            "threshold": controller.threshold,
            "feature_names": controller.feature_names,
            "uses_stream_b": bool(controller.stream_b_features),
        }
    family = rule_results["family_best"][source_name]
    spec = family["spec"]
    (directory / "rules.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return {
        "policy_name": policy_name,
        "controller_id": spec["config_id"],
        "kind": "rule_based",
        "artifact_dir": str(directory.relative_to(ROOT)),
        "threshold": spec["params"].get("jev_threshold") or spec["params"].get("base_threshold"),
        "feature_names": ["jev_score", *(SELECTED_STREAM_B_FEATURES if spec["uses_stream_b"] else [])],
        "uses_stream_b": spec["uses_stream_b"],
        "rule_spec": spec,
    }


def main() -> None:
    started = time.perf_counter()
    cfg = load_step7_1_config()
    out = output_root(cfg)
    max_loops = int(cfg["retrieval"]["max_loops"])
    print("Loading development tables...")
    tables = load_development_tables(cfg)
    train, validation = tables["train"], tables["validation"]
    label_check = verify_label_alignment(cfg, tables)
    split_ids = load_split_ids(resolve_path(cfg["split_manifest"]))
    inspection = {
        "n_train_questions": int(train["question_id"].nunique()),
        "n_validation_questions": int(validation["question_id"].nunique()),
        "n_train_states": int(len(train)),
        "n_validation_states": int(len(validation)),
        "n_train_trajectories": int(train.groupby(["question_id", "condition"]).ngroups),
        "n_validation_trajectories": int(validation.groupby(["question_id", "condition"]).ngroups),
        "label_alignment": label_check,
        "split_overlaps": {
            "train_validation": len(set(split_ids["train"]) & set(split_ids["validation"])),
            "train_test": len(set(split_ids["train"]) & set(split_ids["test"])),
            "validation_test": len(set(split_ids["validation"]) & set(split_ids["test"])),
        },
        "sealed_fresh_test_loaded": False,
        "selection_procedure": cfg["selection"],
    }
    write_json(out / "results" / "dataset_verification.json", json_ready(inspection))

    print("Reproducing Step 7 from saved artifacts...")
    reproduction = reproduce_step7(validation, cfg)
    write_json(
        out / "results" / "step7_reproduction.json",
        json_ready({key: value for key, value in reproduction.items() if key != "replays"}),
    )

    print("Diagnosing Step 7 premature stops...")
    missing_lookup = load_missing_fact_lookup(cfg, "validation")
    diagnosis = {}
    for name in ("jev_only_learned", "jev_plus_stream_b", "dual_stream_tree"):
        diagnosis[name] = diagnose_controller(
            name,
            validation,
            reproduction["replays"][name]["replay"],
            missing_lookup,
        )
        diagnosis[name].pop("cases")
        # Keep a compact case sample for the report without dumping every field twice.
    diagnosis_full = {
        name: diagnose_controller(
            name,
            validation,
            reproduction["replays"][name]["replay"],
            missing_lookup,
        )
        for name in ("jev_only_learned", "jev_plus_stream_b", "dual_stream_tree")
    }
    high_conf = high_confidence_analysis(validation)
    train_ranges = training_feature_ranges(train)
    write_json(out / "results" / "failure_diagnosis.json", json_ready({
        "controllers": {
            name: {key: value for key, value in payload.items() if key != "cases"}
            for name, payload in diagnosis_full.items()
        },
        "high_confidence": high_conf,
        "training_feature_ranges": train_ranges,
        "case_counts": {name: len(payload["cases"]) for name, payload in diagnosis_full.items()},
    }))
    write_json(
        out / "results" / "premature_stop_cases.json",
        json_ready({name: payload["cases"] for name, payload in diagnosis_full.items()}),
    )

    print("Training logistic regression controllers...")
    trained: dict[str, FittedController] = {}
    architecture_eval: dict[str, Any] = {}
    sweeps: dict[str, list[dict[str, Any]]] = {}
    dense = dense_thresholds(
        float(cfg["thresholds"]["dense_start"]),
        float(cfg["thresholds"]["dense_stop"]),
        float(cfg["thresholds"]["dense_step"]),
    )

    raw_probs = validation["jev_score"].to_numpy(dtype=float)
    raw_points = sweep_probabilities("Raw-JEV", validation, raw_probs, dense, max_loops)
    raw_eval = sequential_from_threshold_choice("Raw-JEV", validation, raw_probs, raw_points, cfg)
    architecture_eval["Raw-JEV"] = raw_eval
    sweeps["Raw-JEV"] = raw_points

    for name in ("LR-A", "LR-A-Step", "LR-AB", "LR-B"):
        controller = fit_named(
            FEATURE_SETS[name], train, cfg, model_type="logistic_regression", config_id=name
        )
        probs = probabilities_for(controller, validation, FEATURE_SETS[name])
        points = sweep_probabilities(name, validation, probs, dense, max_loops)
        evaluated = sequential_from_threshold_choice(name, validation, probs, points, cfg)
        controller.threshold = evaluated["threshold"]
        trained[name] = controller
        controller.save(out / "models" / name)
        architecture_eval[name] = evaluated
        sweeps[name] = points
        print(
            f"  {name}: thr={evaluated['threshold']:.2f} "
            f"premature={evaluated['sequential']['aggregate']['premature_stop_rate']:.3f} "
            f"steps={evaluated['sequential']['aggregate']['avg_retrieval_steps']:.3f}"
        )

    print("Selecting decision-tree hyperparameters with grouped CV...")
    tree_selection = {}
    for name in ("DT-A", "DT-A-Step", "DT-AB", "DT-B"):
        print(f"  CV search for {name}...")
        tree_selection[name] = tree_cv_select(train, FEATURE_SETS[name], cfg)
        selected = tree_selection[name]["selected"]
        controller = fit_named(
            FEATURE_SETS[name],
            train,
            cfg,
            model_type="decision_tree",
            config_id=name,
            tree_max_depth=int(selected["max_depth"]),
            tree_min_samples_leaf=int(selected["min_samples_leaf"]),
            class_weight=selected["class_weight"],
        )
        probs = probabilities_for(controller, validation, FEATURE_SETS[name])
        points = sweep_probabilities(name, validation, probs, dense, max_loops)
        evaluated = sequential_from_threshold_choice(name, validation, probs, points, cfg)
        controller.threshold = evaluated["threshold"]
        trained[name] = controller
        controller.save(out / "models" / name)
        architecture_eval[name] = evaluated
        sweeps[name] = points
        print(
            f"  {name}: depth={selected['max_depth']} leaf={selected['min_samples_leaf']} "
            f"weight={selected['class_weight']} thr={evaluated['threshold']:.2f} "
            f"premature={evaluated['sequential']['aggregate']['premature_stop_rate']:.3f} "
            f"steps={evaluated['sequential']['aggregate']['avg_retrieval_steps']:.3f}"
        )
    write_json(out / "results" / "tree_hyperparameter_search.json", json_ready(tree_selection))

    if cfg["boosting"]["enabled"]:
        print("Training limited gradient-boosting controllers...")
        for name in ("GB-A", "GB-AB"):
            controller = fit_named(
                FEATURE_SETS[name], train, cfg, model_type="gradient_boosting", config_id=name
            )
            probs = probabilities_for(controller, validation, FEATURE_SETS[name])
            points = sweep_probabilities(name, validation, probs, dense, max_loops)
            evaluated = sequential_from_threshold_choice(name, validation, probs, points, cfg)
            controller.threshold = evaluated["threshold"]
            trained[name] = controller
            controller.save(out / "models" / name)
            architecture_eval[name] = evaluated
            sweeps[name] = points
            print(
                f"  {name}: thr={evaluated['threshold']:.2f} "
                f"premature={evaluated['sequential']['aggregate']['premature_stop_rate']:.3f} "
                f"steps={evaluated['sequential']['aggregate']['avg_retrieval_steps']:.3f}"
            )

    print("Evaluating rule-based controllers...")
    rule_specs = candidate_rule_specs(train_ranges)
    rule_evals = []
    family_points: dict[str, list[dict[str, Any]]] = {}
    family_best: dict[str, Any] = {}
    target = float(cfg["reliability"]["max_premature_stop_rate"])
    for spec in rule_specs:
        evaluated = evaluate_rule_spec(spec, validation, max_loops)
        rule_evals.append(
            {
                "spec": spec,
                "point": evaluated["point"],
                "aggregate": evaluated["sequential"]["aggregate"],
            }
        )
        family_points.setdefault(spec["family"], []).append(evaluated["point"])
        family_key = (
            f"rule_dual_{spec['family']}"
            if spec["uses_stream_b"]
            else f"rule_jev_{spec['family']}"
        )
        current = family_best.get(family_key)
        point = evaluated["point"]
        better = False
        if current is None:
            better = True
        else:
            current_ok = current["point"]["premature_stop_rate"] <= target
            new_ok = point["premature_stop_rate"] <= target
            if new_ok and not current_ok:
                better = True
            elif new_ok == current_ok:
                if new_ok:
                    better = (
                        point["avg_retrieval_steps"],
                        point["premature_stop_rate"],
                    ) < (
                        current["point"]["avg_retrieval_steps"],
                        current["point"]["premature_stop_rate"],
                    )
                else:
                    better = point["premature_stop_rate"] < current["point"]["premature_stop_rate"]
        if better:
            family_best[family_key] = {
                "spec": spec,
                "point": point,
                "replay": evaluated["replay"],
                "uses_stream_b": spec["uses_stream_b"],
                "sequential": evaluated["sequential"],
            }
        print(
            f"  {spec['config_id']}: premature={point['premature_stop_rate']:.3f} "
            f"steps={point['avg_retrieval_steps']:.3f}"
        )
    write_json(out / "results" / "rule_experiments.json", json_ready(rule_evals))

    print("Evaluating fixed-budget and oracle baselines...")
    baselines = {"fixed_k": {}}
    for k in range(1, 7):
        replay = fixed_k_replay(validation, k, max_loops)
        summary = summarise_enriched(replay)
        baselines["fixed_k"][str(k)] = {
            "sequential": summary,
            "replay": replay,
            "note": (
                "Fixed-k termination is not a controller STOP. Premature-stop rate "
                "is therefore zero by definition, while insufficient-evidence "
                "termination remains reported."
            ),
        }
    oracle = oracle_and_budget_baselines(validation, max_loops)
    baselines["oracle"] = oracle["earliest_sufficient_oracle"]
    baselines["full_budget"] = oracle["fixed_budget"]

    print("Building operating-point protocols...")
    for family_key, payload in family_best.items():
        sweeps[family_key] = family_points[
            payload["spec"]["family"]
        ]
        architecture_eval[family_key] = {
            "name": family_key,
            "threshold": payload["spec"]["params"].get("jev_threshold")
            or payload["spec"]["params"].get("base_threshold"),
            "sequential": payload["sequential"],
            "replay": payload["replay"],
            "rule_spec": payload["spec"],
        }
    protocol = protocol_tables(
        sweeps,
        reliability_targets=list(cfg["reliability"]["sensitivity_targets"]),
        cost_targets=list(cfg["operating_points"]["cost_targets"]),
        cost_tolerance=float(cfg["operating_points"]["cost_tolerance"]),
    )
    protocol["_sweeps"] = sweeps

    print("Selecting final configuration with the frozen procedure...")
    serial_architecture = {
        name: {
            "threshold": payload.get("threshold"),
            "sequential": payload["sequential"],
            "state_metrics": payload.get("state_metrics"),
            "constraint_met": payload.get("constraint_met"),
            "rule_spec": payload.get("rule_spec"),
        }
        for name, payload in architecture_eval.items()
    }
    selection = choose_final_configuration(
        serial_architecture,
        {"family_best": family_best},
        protocol,
        cfg,
    )

    print("Running paired bootstrap comparisons...")
    bootstrap_pairs = [
        ("LR-A", "LR-AB"),
        ("DT-A", "DT-AB"),
        ("DT-A-Step", "DT-AB"),
        ("GB-A", "GB-AB"),
    ]
    # Add best dual rule vs best JEV-only safeguard if present.
    dual_rule_names = [name for name in family_best if name.startswith("rule_dual_")]
    jev_rule_names = [name for name in family_best if name.startswith("rule_jev_")]
    bootstrap = {}
    metrics = [
        "premature_stop_rate",
        "avg_retrieval_steps",
        "evidence_sufficiency_at_termination",
        "correct_stop_rate",
        "recoverable_premature_stop_rate",
    ]
    for left, right in bootstrap_pairs:
        if left not in architecture_eval or right not in architecture_eval:
            continue
        bootstrap[f"{right}_minus_{left}"] = {
            metric: fast_question_grouped_bootstrap_delta(
                architecture_eval[left]["replay"],
                architecture_eval[right]["replay"],
                metric,
                iterations=int(cfg["bootstrap"]["iterations"]),
                seed=int(cfg["bootstrap"]["seed"]),
            )
            for metric in metrics
        }

    print("Measuring runtime overhead...")
    runtime_controllers = {
        "LR-A": trained["LR-A"],
        "LR-AB": trained["LR-AB"],
        "DT-A": trained["DT-A"],
        "DT-AB": trained["DT-AB"],
    }
    if "GB-AB" in trained:
        runtime_controllers["GB-AB"] = trained["GB-AB"]
    if dual_rule_names:
        runtime_controllers["rule_dual"] = make_rule_controller(
            family_best[dual_rule_names[0]]["spec"]
        )
    runtime = measure_runtime(runtime_controllers, validation, cfg)
    sizes = {
        name: model_size_bytes(out / "models" / name)
        for name in trained
    }

    print("Freezing proposed and reference controllers...")
    frozen_root = resolve_path(cfg["outputs"]["frozen_root"])
    proposed_name = selection["proposed"]["name"]
    reference_name = selection["jev_only_reference"]["name"]
    proposed_policy = freeze_policy(
        frozen_root=frozen_root,
        policy_name="proposed_dual_stream",
        source_name=proposed_name,
        architecture_results=architecture_eval,
        trained=trained,
        rule_results={"family_best": family_best},
        cfg=cfg,
    )
    reference_policy = freeze_policy(
        frozen_root=frozen_root,
        policy_name="jev_only_baseline",
        source_name=reference_name,
        architecture_results=architecture_eval,
        trained=trained,
        rule_results={"family_best": family_best},
        cfg=cfg,
    )
    frozen_config = {
        "schema_version": "final_controller_v1",
        "experiment_id": cfg["experiment_id"],
        "frozen": True,
        "sealed_fresh_test_used": False,
        "retrieval_budget": max_loops,
        "selected_stream_b_features": SELECTED_STREAM_B_FEATURES,
        "feature_ordering": {
            "proposed_dual_stream": proposed_policy["feature_names"],
            "jev_only_baseline": reference_policy["feature_names"],
        },
        "default_policy": selection["default_policy"],
        "policies": {
            "proposed_dual_stream": proposed_policy,
            "jev_only_baseline": reference_policy,
        },
        "selection": selection,
        "dataset": {
            "train_questions": 1000,
            "validation_questions": 300,
            "split_manifest": cfg["split_manifest"],
        },
        "random_seed": cfg["seed"],
        "runtime_dependencies": [
            "scikit-learn",
            "numpy",
            "pandas",
            "spacy",
            "en_core_web_sm",
        ],
        "inference_interface": "src/controller_inference.py::predict_stop",
        "notes": (
            "Both policies remain selectable. The sealed test was not used. "
            "Further controller optimisation is closed unless a genuine "
            "implementation defect or leakage issue is found."
        ),
    }
    write_json(frozen_root / "final_controller_config.json", json_ready(frozen_config))

    # Fresh-process style load check.
    loaded_default = predict_stop(
        {
            "question": "runtime-check",
            "jev_score": 0.8,
            "retrieval_step": 2,
            "stream_b_features": {
                name: float(validation.iloc[0][name]) for name in SELECTED_STREAM_B_FEATURES
            },
            "max_retrieval_budget": 6,
            "retrieval_history": [],
        },
        frozen_config,
    )
    loaded_reference = predict_stop(
        {
            "jev_score": 0.8,
            "retrieval_step": 2,
            "stream_b_features": {
                name: float(validation.iloc[0][name]) for name in SELECTED_STREAM_B_FEATURES
            },
        },
        frozen_config,
        policy_name="jev_only_baseline",
    )

    tree_text = None
    if "DT-AB" in trained:
        tree_text = export_text(
            trained["DT-AB"].model,
            feature_names=trained["DT-AB"].feature_names,
            max_depth=4,
        )
        (out / "results" / "dt_ab_tree.txt").write_text(tree_text, encoding="utf-8")

    plots = make_plots(
        serial_architecture,
        protocol,
        {
            name: {
                "recoverable_n": diagnosis_full[name]["recoverable_n"],
                "unrecoverable_n": diagnosis_full[name]["unrecoverable_n"],
            }
            for name in diagnosis_full
        },
        high_conf,
        runtime,
        tree_text,
        out / "plots",
        cfg,
    )

    # Drop bulky arrays before writing the summary.
    protocol_to_save = {key: value for key, value in protocol.items() if key != "_sweeps"}
    summary = {
        "experiment_id": cfg["experiment_id"],
        "sealed_fresh_test_loaded": False,
        "selection_procedure": cfg["selection"],
        "dataset": inspection,
        "step7_reproduction": {
            key: value for key, value in reproduction.items() if key != "replays"
        },
        "failure_diagnosis": {
            name: {key: value for key, value in payload.items() if key != "cases"}
            for name, payload in diagnosis_full.items()
        },
        "high_confidence": high_conf,
        "architecture_results": serial_architecture,
        "tree_hyperparameter_search": {
            name: payload["selected"] for name, payload in tree_selection.items()
        },
        "rule_family_best": {
            name: {
                "spec": payload["spec"],
                "point": payload["point"],
                "aggregate": payload["sequential"]["aggregate"],
            }
            for name, payload in family_best.items()
        },
        "rule_experiment_count": len(rule_evals),
        "baselines": {
            "fixed_k": {
                key: value["sequential"]["aggregate"]
                for key, value in baselines["fixed_k"].items()
            },
            "full_budget": baselines["full_budget"]["aggregate"],
            "oracle": baselines["oracle"]["aggregate"],
        },
        "operating_points": protocol_to_save,
        "bootstrap": bootstrap,
        "runtime": runtime,
        "model_sizes_bytes": sizes,
        "final_selection": selection,
        "frozen_config_path": str((frozen_root / "final_controller_config.json").relative_to(ROOT)),
        "fresh_load_check": {
            "default": loaded_default,
            "jev_only_baseline": loaded_reference,
        },
        "plots": plots,
        "elapsed_sec": time.perf_counter() - started,
    }
    write_json(out / "results" / "step7_1_summary.json", json_ready(summary))
    write_json(
        out / "results" / "operating_point_sweeps.json",
        json_ready({name: points for name, points in sweeps.items()}),
    )
    print(f"Wrote Step 7.1 outputs to {out}")
    print(f"Scenario {selection['scenario']}: proposed={proposed_name} reference={reference_name}")
    print(f"Default policy: {selection['default_policy']}")
    print(f"Elapsed seconds: {summary['elapsed_sec']:.1f}")


if __name__ == "__main__":
    main()
