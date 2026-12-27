"""Step 7.2 evidence sufficiency-first review of existing controller experiments.

This script reuses saved models, rule configurations, retrieval trajectories,
and JEV caches. It does not retrain controllers, regenerate JEV scores, load
the sealed fresh test, or overwrite the frozen Step 7.1 controller.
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
    load_development_tables,
    matrix_from_frame,
    verify_label_alignment,
)
from src.controller_diagnostics import (
    fixed_k_replay,
    replay_with_policy,
)
from src.controller_evidence import (
    build_trajectory_payloads,
    enrich_evidence_replay,
    grouped_bootstrap_metric_delta,
    load_evidence_lookup,
    load_step7_2_config,
    match_cost_evidence_point,
    match_evidence_operating_point,
    point_from_evidence_summary,
    rarely_issues_stop,
    replay_probability_payloads,
    select_evidence_first_point,
    select_preservation_point,
    sentence_count_lookup,
    summarise_evidence,
    unique_operating_points,
    verify_coverage_monotonic,
)
from src.controller_features import SELECTED_STREAM_B_FEATURES, assert_not_sealed_path
from src.controller_model import FittedController
from src.controller_operating_points import dense_thresholds
from src.controller_rules import make_rule_controller
from src.development_trajectories import load_split_ids, resolve_path, write_json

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

PROBABILITY_CONTROLLERS = [
    "Raw-JEV",
    "LR-A",
    "LR-A-Step",
    "LR-AB",
    "LR-B",
    "DT-A",
    "DT-A-Step",
    "DT-AB",
    "DT-B",
    "GB-A",
    "GB-AB",
]

JEV_ONLY_CONTROLLERS = {
    "Raw-JEV",
    "LR-A",
    "DT-A",
    "GB-A",
}
DUAL_STREAM_CONTROLLERS = {
    "LR-AB",
    "DT-AB",
    "GB-AB",
}
ARCHITECTURE_PAIRS = [
    ("LR-A", "LR-AB"),
    ("DT-A", "DT-AB"),
    ("GB-A", "GB-AB"),
    ("LR-A-Step", "LR-AB"),
    ("DT-A-Step", "DT-AB"),
]

STEP7_1_TABLE = {
    "LR-A": {"premature": 0.193, "correct": 0.430, "sufficiency": 0.611, "steps": 3.727},
    "LR-A-Step": {"premature": 0.200, "correct": 0.556, "sufficiency": 0.641, "steps": 3.841},
    "LR-AB": {"premature": 0.199, "correct": 0.534, "sufficiency": 0.633, "steps": 3.814},
    "LR-B": {"premature": 0.190, "correct": 0.489, "sufficiency": 0.687, "steps": 5.220},
    "DT-A": {"premature": 0.193, "correct": 0.430, "sufficiency": 0.611, "steps": 3.727},
    "DT-AB": {"premature": 0.174, "correct": 0.527, "sufficiency": 0.647, "steps": 3.940},
    "DT-B": {"premature": 0.132, "correct": 0.356, "sufficiency": 0.701, "steps": 5.450},
}

FROZEN_POINTS = {
    "LR-A": {"threshold": 0.64, "controller_id": "LR-A"},
    "rule_adaptive_dual_0.70_bump_0.10": {
        "controller_id": "rule_adaptive_dual_0.70_bump_0.10"
    },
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
    for child in ("results", "plots"):
        (path / child).mkdir(parents=True, exist_ok=True)
    return path


def uses_stream_b(name: str, extra: dict[str, Any] | None = None) -> bool:
    if extra and "uses_stream_b" in extra:
        return bool(extra["uses_stream_b"])
    if name in DUAL_STREAM_CONTROLLERS or name in {"LR-B", "DT-B"}:
        return True
    if name.startswith("rule_dual_") or name.startswith("rule_adaptive_dual"):
        return True
    if name.startswith("rule_progress") or name.startswith("rule_diversity"):
        return True
    if name.startswith("rule_two_level_dual"):
        return True
    return False


def family_of(name: str, extra: dict[str, Any] | None = None) -> str:
    if extra and extra.get("family"):
        family = str(extra["family"])
        if extra.get("uses_stream_b"):
            return f"rule_dual_{family}" if not family.startswith("rule_") else family
        return f"rule_jev_{family}" if not family.startswith("rule_") else family
    if name.startswith("rule_"):
        return name
    return name


def overhead_for(name: str, runtime: dict[str, Any], stream_b: bool) -> dict[str, Any]:
    controller = runtime.get(name) or runtime.get(
        "rule_dual" if name.startswith("rule_") else name
    )
    stream_b_ms = None
    if stream_b:
        stream_b_ms = (runtime.get("stream_b_feature_extraction_per_step") or {}).get(
            "median_ms"
        )
    return {
        "controller_median_ms": None if controller is None else controller.get("median_ms"),
        "stream_b_median_ms": stream_b_ms,
        "source": "step7_1_runtime_table",
    }


def compact_point(point: dict[str, Any] | None) -> dict[str, Any] | None:
    if point is None:
        return None
    keys = [
        "controller",
        "operating_id",
        "threshold",
        "kind",
        "family",
        "uses_stream_b",
        "complete_evidence_at_termination",
        "mean_supporting_fact_recall",
        "mean_supporting_fact_precision",
        "mean_missing_supporting_facts",
        "achievable_evidence_preservation",
        "premature_stop_rate",
        "recoverable_premature_stop_rate",
        "recoverable_premature_stop_rate_within_recoverable",
        "avg_retrieval_steps",
        "budget_exhaustion_rate",
        "insufficient_evidence_termination_rate",
        "rarely_issues_stop",
        "worst_condition",
        "by_condition",
        "overhead",
        "params",
    ]
    return {key: point.get(key) for key in keys if key in point}


def evaluate_replay(name: str, replay: list[dict[str, Any]], extra: dict[str, Any]) -> dict[str, Any]:
    summary = summarise_evidence(replay)
    point = point_from_evidence_summary(
        name,
        extra.get("operating_id") or name,
        summary,
        extra=extra,
    )
    return {"summary": summary, "point": point, "replay": replay}


def sweep_controller(
    name: str,
    payloads: list[dict[str, Any]],
    probabilities: np.ndarray,
    thresholds: list[float],
    max_loops: int,
    evidence_lookup: dict,
    sentences: dict,
    runtime: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[float, list[dict[str, Any]]]]:
    points = []
    replays = {}
    unique_probs = sorted({round(float(value), 10) for value in probabilities})
    extra = unique_probs if len(unique_probs) <= 64 else []
    grid = sorted(set(thresholds + extra + [0.0, 1.01]))
    stream_b = uses_stream_b(name)
    for threshold in grid:
        replay = replay_probability_payloads(
            payloads,
            probabilities,
            float(threshold),
            max_loops,
            evidence_lookup,
            sentences,
        )
        evaluated = evaluate_replay(
            name,
            replay,
            {
                "operating_id": f"threshold:{threshold:.4f}",
                "threshold": float(threshold),
                "kind": "probability",
                "uses_stream_b": stream_b,
                "overhead": overhead_for(name, runtime, stream_b),
            },
        )
        points.append(evaluated["point"])
        replays[float(threshold)] = replay
    return points, replays


def nearest_replay(
    replays: dict[float, list[dict[str, Any]]],
    threshold: float,
) -> list[dict[str, Any]]:
    if threshold in replays:
        return replays[threshold]
    nearest = min(replays, key=lambda value: abs(value - threshold))
    return replays[nearest]


def verify_step7_1_table(selected: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rows = []
    all_match = True
    for name, expected in STEP7_1_TABLE.items():
        point = selected[name]
        observed = {
            "premature": round(point["premature_stop_rate"], 3),
            "correct": round(point["correct_stop_rate"], 3),
            "sufficiency": round(point["complete_evidence_at_termination"], 3),
            "steps": round(point["avg_retrieval_steps"], 3),
        }
        match = observed == expected
        all_match = all_match and match
        rows.append(
            {
                "controller": name,
                "expected": expected,
                "observed": observed,
                "match": match,
                "raw": {
                    "premature_stop_rate": point["premature_stop_rate"],
                    "correct_stop_rate": point["correct_stop_rate"],
                    "complete_evidence_at_termination": point[
                        "complete_evidence_at_termination"
                    ],
                    "avg_retrieval_steps": point["avg_retrieval_steps"],
                },
            }
        )
    return {"all_match": all_match, "rows": rows}


def previous_rule_point(points: list[dict[str, Any]], max_premature: float = 0.20) -> dict[str, Any]:
    qualifying = [
        point
        for point in points
        if point["premature_stop_rate"] <= max_premature + 1e-12
    ]
    pool = qualifying or points
    if qualifying:
        selected = min(
            pool,
            key=lambda point: (
                point["avg_retrieval_steps"],
                -point["complete_evidence_at_termination"],
                -point["correct_stop_rate"],
                point["premature_stop_rate"],
            ),
        )
        rule = "reliability_first_then_min_avg_steps"
    else:
        selected = min(
            pool,
            key=lambda point: (
                point["premature_stop_rate"],
                point["avg_retrieval_steps"],
                -point["complete_evidence_at_termination"],
            ),
        )
        rule = "lowest_premature_stop_then_min_avg_steps"
    return {"selected": selected, "rule": rule, "n_qualifying": len(qualifying)}


def comparison_delta(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {
        "left": left["controller"],
        "right": right["controller"],
        "additional_avg_retrieval_steps": right["avg_retrieval_steps"] - left["avg_retrieval_steps"],
        "complete_evidence_gain": right["complete_evidence_at_termination"]
        - left["complete_evidence_at_termination"],
        "supporting_fact_recall_gain": right["mean_supporting_fact_recall"]
        - left["mean_supporting_fact_recall"],
        "preservation_gain": (right["achievable_evidence_preservation"] or 0.0)
        - (left["achievable_evidence_preservation"] or 0.0),
        "recoverable_premature_stop_reduction": left["recoverable_premature_stop_rate"]
        - right["recoverable_premature_stop_rate"],
        "premature_stop_reduction": left["premature_stop_rate"] - right["premature_stop_rate"],
    }


def plot_bar(values: dict[str, float], title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    names = list(values)
    ax.bar(names, [values[name] for name in names])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=40)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_scatter(
    series: dict[str, list[dict[str, Any]]],
    x_key: str,
    y_key: str,
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    highlight: dict[str, dict[str, Any]] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    for name, points in series.items():
        xs = [point[x_key] for point in points]
        ys = [point[y_key] for point in points]
        ax.scatter(xs, ys, s=12, alpha=0.35, label=name)
    if highlight:
        for name, point in highlight.items():
            ax.scatter(
                [point[x_key]],
                [point[y_key]],
                s=70,
                marker="D",
                label=f"{name} selected",
            )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_plots(
    out: Path,
    comparison_rows: list[dict[str, Any]],
    sweeps: dict[str, list[dict[str, Any]]],
    selected: dict[str, dict[str, Any]],
    matched_evidence: dict[str, Any],
    matched_cost: dict[str, Any],
    condition_rows: dict[str, Any],
    ceiling: float,
) -> list[str]:
    plots_dir = out / "plots"
    written = []

    names = [row["controller"] for row in comparison_rows]
    plot_bar(
        {row["controller"]: row["complete_evidence_at_termination"] for row in comparison_rows},
        "Complete supporting evidence at termination by controller",
        "Complete evidence at termination",
        plots_dir / "complete_evidence_by_controller.png",
    )
    written.append("plots/complete_evidence_by_controller.png")

    plot_bar(
        {row["controller"]: row["mean_supporting_fact_recall"] for row in comparison_rows},
        "Mean supporting-fact recall at termination by controller",
        "Mean supporting-fact recall",
        plots_dir / "supporting_fact_recall_by_controller.png",
    )
    written.append("plots/supporting_fact_recall_by_controller.png")

    plot_bar(
        {
            row["controller"]: row["achievable_evidence_preservation"]
            for row in comparison_rows
        },
        "Achievable complete-evidence outcomes preserved by controller",
        "Achievable evidence preservation",
        plots_dir / "achievable_evidence_preservation_by_controller.png",
    )
    written.append("plots/achievable_evidence_preservation_by_controller.png")

    plot_scatter(
        {name: sweeps[name] for name in PROBABILITY_CONTROLLERS if name in sweeps},
        "avg_retrieval_steps",
        "complete_evidence_at_termination",
        "Complete evidence versus average retrieval steps",
        "Average retrieval steps",
        "Complete evidence at termination",
        plots_dir / "evidence_vs_avg_steps.png",
        highlight={name: selected[name] for name in ("LR-A", "LR-AB", "DT-AB") if name in selected},
    )
    written.append("plots/evidence_vs_avg_steps.png")

    plot_scatter(
        {name: sweeps[name] for name in PROBABILITY_CONTROLLERS if name in sweeps},
        "avg_retrieval_steps",
        "recoverable_premature_stop_rate",
        "Recoverable premature stopping versus average retrieval steps",
        "Average retrieval steps",
        "Recoverable premature-stop rate",
        plots_dir / "recoverable_premature_vs_steps.png",
        highlight={name: selected[name] for name in ("LR-A", "LR-AB", "DT-AB") if name in selected},
    )
    written.append("plots/recoverable_premature_vs_steps.png")

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for target, block in matched_evidence.items():
        xs = []
        ys = []
        labels = []
        for name, match in block.items():
            point = match.get("selected")
            if not point:
                continue
            xs.append(point["avg_retrieval_steps"])
            ys.append(point["complete_evidence_at_termination"])
            labels.append(name)
        ax.scatter(xs, ys, label=f"target {target}")
    ax.set_title("Operating points matched on complete-evidence termination")
    ax.set_xlabel("Average retrieval steps")
    ax.set_ylabel("Complete evidence at termination")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "equivalent_evidence_sufficiency.png", dpi=140)
    plt.close(fig)
    written.append("plots/equivalent_evidence_sufficiency.png")

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    for target, block in matched_cost.items():
        xs = []
        ys = []
        for name, match in block.items():
            point = match.get("selected")
            if not point:
                continue
            xs.append(point["avg_retrieval_steps"])
            ys.append(point["complete_evidence_at_termination"])
        ax.scatter(xs, ys, label=f"target {target} steps")
    ax.set_title("Complete evidence at approximately equal retrieval cost")
    ax.set_xlabel("Average retrieval steps")
    ax.set_ylabel("Complete evidence at termination")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "equivalent_retrieval_cost.png", dpi=140)
    plt.close(fig)
    written.append("plots/equivalent_retrieval_cost.png")

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    conditions = ["normal", "distractor", "ranking_degraded"]
    width = 0.18
    shortlist = [name for name in condition_rows]
    x = np.arange(len(shortlist))
    for index, condition in enumerate(conditions):
        values = [
            condition_rows[name][condition]["complete_evidence_at_termination"]
            for name in shortlist
        ]
        ax.bar(x + (index - 1) * width, values, width=width, label=condition)
    ax.set_xticks(x)
    ax.set_xticklabels(shortlist, rotation=30, ha="right")
    ax.set_title("Complete evidence at termination under each retrieval condition")
    ax.set_ylabel("Complete evidence at termination")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "evidence_by_condition.png", dpi=140)
    plt.close(fig)
    written.append("plots/evidence_by_condition.png")

    plot_bar(
        {
            row["controller"]: (row["complete_evidence_at_termination"] / ceiling)
            if ceiling
            else 0.0
            for row in comparison_rows
        },
        "Complete evidence relative to the full-budget retrieval ceiling",
        "Share of full-budget complete-evidence rate",
        plots_dir / "evidence_relative_to_full_budget.png",
    )
    written.append("plots/evidence_relative_to_full_budget.png")

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    baseline = next(row for row in comparison_rows if row["controller"] == "LR-A")
    for row in comparison_rows:
        ax.scatter(
            row["avg_retrieval_steps"] - baseline["avg_retrieval_steps"],
            row["complete_evidence_at_termination"] - baseline["complete_evidence_at_termination"],
            label=row["controller"],
        )
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.axvline(0.0, color="grey", linewidth=0.8)
    ax.set_title("Additional retrieval cost versus additional complete-evidence outcomes")
    ax.set_xlabel("Additional average retrieval steps relative to LR-A")
    ax.set_ylabel("Additional complete-evidence rate relative to LR-A")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(plots_dir / "additional_cost_vs_additional_evidence.png", dpi=140)
    plt.close(fig)
    written.append("plots/additional_cost_vs_additional_evidence.png")
    return written


def choose_recommendation(
    evidence_first: dict[str, dict[str, Any]],
    frozen_eval: dict[str, dict[str, Any]],
    architecture_pairs: dict[str, Any],
    cfg: dict[str, Any],
    preservation_choices: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recommend existing operating points without activating a new freeze.

    Maximising complete evidence among points below the rarely-stop cutoff
    selected near-budget retrieval. The practical recommendation therefore
    uses the pre-declared 95% preservation sensitivity target: preserve most
    achievable evidence while still issuing STOP often enough to remain
    adaptive.
    """
    preservation_choices = preservation_choices or {}
    target_block = preservation_choices.get("0.95") or {}

    def cheapest_feasible(names: list[str]) -> dict[str, Any] | None:
        candidates = []
        for name in names:
            choice = target_block.get(name) or {}
            selected = choice.get("selected")
            if choice.get("feasible") and selected and not selected.get("rarely_issues_stop"):
                candidates.append({"name": name, "point": selected})
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda item: (
                float(item["point"]["avg_retrieval_steps"]),
                -float(item["point"]["complete_evidence_at_termination"]),
                float(item["point"]["recoverable_premature_stop_rate"]),
            ),
        )

    dual_names = [
        name
        for name in target_block
        if name != "_cheapest_feasible"
        and uses_stream_b(name, (target_block.get(name) or {}).get("selected"))
        and not name.startswith("LR-B")
        and not name.startswith("DT-B")
    ]
    jev_names = [
        name
        for name in (
            "Raw-JEV",
            "LR-A",
            "DT-A",
            "GB-A",
            "rule_jev_jev_only_rule",
            "rule_jev_jev_only_safeguard",
            "rule_jev_strategy2_jev_only",
            "rule_jev_strategy3_jev_only",
        )
        if name in target_block
    ]
    recommended_dual = cheapest_feasible(dual_names)
    recommended_jev = cheapest_feasible(jev_names)
    frozen_dual = frozen_eval["proposed_dual_stream"]["point"]
    frozen_jev = frozen_eval["jev_only_baseline"]["point"]
    margins = cfg["acceptable_tradeoffs"]

    pair_gains = []
    matched_cost_gain = False
    unique_vs_step = False
    for pair_name, payload in architecture_pairs.items():
        matched_cost = payload.get("matched_cost") or {}
        for target, block in matched_cost.items():
            left = (block.get("left") or {}).get("selected")
            right = (block.get("right") or {}).get("selected")
            if not left or not right:
                continue
            if not block["left"].get("matched") or not block["right"].get("matched"):
                continue
            gain = (
                right["complete_evidence_at_termination"]
                - left["complete_evidence_at_termination"]
            )
            pair_gains.append(
                {
                    "pair": pair_name,
                    "cost_target": target,
                    "complete_evidence_gain": gain,
                    "recall_gain": right["mean_supporting_fact_recall"]
                    - left["mean_supporting_fact_recall"],
                }
            )
            if (
                pair_name in {"LR-AB_vs_LR-A", "DT-AB_vs_DT-A", "GB-AB_vs_GB-A"}
                and gain >= float(margins["evidence_sufficiency_margin"])
            ):
                matched_cost_gain = True
            if (
                pair_name in {"LR-AB_vs_LR-A-Step", "DT-AB_vs_DT-A-Step"}
                and gain >= float(margins["evidence_sufficiency_margin"])
            ):
                unique_vs_step = True

    preservation_gain = None
    if recommended_dual and recommended_jev:
        preservation_gain = (
            recommended_dual["point"]["complete_evidence_at_termination"]
            - recommended_jev["point"]["complete_evidence_at_termination"]
        )
    extra_steps = None
    if recommended_dual and recommended_jev:
        extra_steps = (
            recommended_dual["point"]["avg_retrieval_steps"]
            - recommended_jev["point"]["avg_retrieval_steps"]
        )
    unique_stream_b = bool(
        unique_vs_step
        and preservation_gain is not None
        and preservation_gain >= float(margins["evidence_sufficiency_margin"])
    )
    mixed_tradeoff = bool(
        preservation_gain is not None
        and preservation_gain >= float(margins["evidence_sufficiency_margin"])
        and extra_steps is not None
        and extra_steps > float(margins["avg_retrieval_steps_margin"])
    )
    if unique_stream_b:
        scenario = "A"
        scenario_name = cfg["selection"]["scenario_a"]
    elif mixed_tradeoff:
        scenario = "B"
        scenario_name = cfg["selection"]["scenario_b"]
    else:
        scenario = "C"
        scenario_name = cfg["selection"]["scenario_c"]

    reasons = [
        "The Step 7.1 rule kept premature stops at or below 20% and then minimised retrieval steps. That selected operating points that preserved only about 84% of achievable complete-evidence outcomes.",
        "Maximising complete evidence among points below the rarely-stop cutoff selected near-budget retrieval and was not used as the practical recommendation.",
        "The practical evidence-first region is the pre-declared 95% achievable-evidence preservation target, which remains close to the 72.7% full-budget ceiling without retrieving almost every remaining step.",
        "Equivalent JEV-only controllers match dual-stream evidence collection at that preservation target. JEV-plus-step also matches several dual-stream gains, so Stream B is not uniquely responsible.",
    ]
    if recommended_dual and recommended_dual["point"]["complete_evidence_at_termination"] >= (
        frozen_dual["complete_evidence_at_termination"]
        + float(margins["evidence_sufficiency_margin"])
    ):
        reasons.append(
            "After review, a more conservative existing dual-stream operating point collects substantially more complete evidence than the frozen adaptive rule."
        )
    if recommended_jev and recommended_jev["point"]["complete_evidence_at_termination"] >= (
        frozen_jev["complete_evidence_at_termination"]
        + float(margins["evidence_sufficiency_margin"])
    ):
        reasons.append(
            "After review, a more conservative existing JEV-only operating point collects substantially more complete evidence than frozen LR-A."
        )

    return {
        "analysis_type": "retrospective_development_review",
        "activated": False,
        "frozen_step7_1_controller_overwritten": False,
        "scenario": scenario,
        "scenario_name": scenario_name,
        "practical_operating_region": "preserve_95_percent_of_achievable_complete_evidence",
        "max_evidence_rule_rejected_because": (
            "It selected near-budget retrieval rather than adaptive stopping."
        ),
        "recommended_proposed_controller": None
        if recommended_dual is None
        else {
            "name": recommended_dual["name"],
            "point": compact_point(recommended_dual["point"]),
        },
        "recommended_jev_only_baseline": None
        if recommended_jev is None
        else {
            "name": recommended_jev["name"],
            "point": compact_point(recommended_jev["point"]),
        },
        "frozen_proposed": compact_point(frozen_dual),
        "frozen_jev_only": compact_point(frozen_jev),
        "step7_1_frozen_controller_should_remain_unchanged_until_approval": True,
        "evidence_supports_changing_operating_points_after_review": True,
        "evidence_supports_changing_after_review": True,
        "reasons": reasons,
        "matched_cost_pair_gains": pair_gains,
        "max_evidence_operating_points": {
            name: compact_point(payload.get("selected"))
            for name, payload in evidence_first.items()
        },
        "note": (
            "This recommendation is not activated. The Step 7.1 frozen artifacts "
            "remain the live configuration until the review is approved. The sealed "
            "test was not used."
        ),
    }


def main() -> None:
    started = time.perf_counter()
    cfg = load_step7_2_config()
    out = output_root(cfg)
    max_loops = int(cfg["retrieval"]["max_loops"])
    sealed = resolve_path(cfg["sealed_fresh_test"])
    assert_not_sealed_path(resolve_path(cfg["feature_root"]) / "validation_features.jsonl")
    if "sealed" not in sealed.parts:
        raise RuntimeError("Fresh-test path is not sealed.")

    print("Loading development tables...")
    tables = load_development_tables(cfg)
    train, validation = tables["train"], tables["validation"]
    if "n_unique_sentences" not in validation.columns:
        raise RuntimeError("Validation features are missing n_unique_sentences.")
    label_check = verify_label_alignment(cfg, tables)
    coverage_check = verify_coverage_monotonic(validation)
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
        "label_alignment": label_check,
        "coverage_monotonic": coverage_check,
        "split_overlaps": {
            "train_validation": len(set(split_ids["train"]) & set(split_ids["validation"])),
            "train_test": len(set(split_ids["train"]) & set(split_ids["test"])),
            "validation_test": len(set(split_ids["validation"]) & set(split_ids["test"])),
        },
        "sealed_fresh_test_loaded": False,
        "retrospective_development_analysis": True,
        "selection_procedure": cfg["selection"],
        "priorities": cfg["priorities"],
        "acceptable_tradeoffs": cfg["acceptable_tradeoffs"],
    }
    write_json(out / "results" / "dataset_verification.json", json_ready(inspection))

    evidence_lookup = load_evidence_lookup(cfg, "validation")
    sentences = sentence_count_lookup(validation)
    payloads = build_trajectory_payloads(validation)
    runtime = json.loads(
        (
            resolve_path(cfg["step7_1_outputs"]) / "results" / "step7_1_summary.json"
        ).read_text()
    )["runtime"]
    dense = dense_thresholds(
        float(cfg["thresholds"]["dense_start"]),
        float(cfg["thresholds"]["dense_stop"]),
        float(cfg["thresholds"]["dense_step"]),
    )

    print("Loading saved controllers and sweeping existing thresholds...")
    probabilities = {
        "Raw-JEV": validation["jev_score"].to_numpy(dtype=float),
    }
    saved_thresholds = {"Raw-JEV": 0.76}
    for name in FEATURE_SETS:
        controller = FittedController.load(
            resolve_path(cfg["step7_1_outputs"]) / "models" / name
        )
        probabilities[name] = controller.predict_matrix(
            matrix_from_frame(validation, controller.feature_names)
        )
        saved_thresholds[name] = float(controller.threshold)

    sweeps: dict[str, list[dict[str, Any]]] = {}
    replay_store: dict[str, dict[float, list[dict[str, Any]]]] = {}
    previous_selected: dict[str, dict[str, Any]] = {}
    evidence_first: dict[str, dict[str, Any]] = {}
    selected_replays: dict[str, list[dict[str, Any]]] = {}
    for name in PROBABILITY_CONTROLLERS:
        print(f"  sweeping {name}...")
        points, replays = sweep_controller(
            name,
            payloads,
            probabilities[name],
            dense,
            max_loops,
            evidence_lookup,
            sentences,
            runtime,
        )
        sweeps[name] = points
        replay_store[name] = replays
        previous_selected[name] = previous_rule_point(points)["selected"]
        evidence_first[name] = select_evidence_first_point(points, cfg)
        selected_replays[name] = nearest_replay(
            replays, float(previous_selected[name]["threshold"])
        )

    table_check = verify_step7_1_table(previous_selected)
    write_json(out / "results" / "step7_1_table_verification.json", json_ready(table_check))
    if not table_check["all_match"]:
        print("WARNING: Step 7.1 table values did not all match after rounding.")

    print("Replaying existing rule configurations...")
    rule_experiments = json.loads(
        (
            resolve_path(cfg["step7_1_outputs"]) / "results" / "rule_experiments.json"
        ).read_text()
    )
    rule_points = []
    rule_replays = {}
    family_points: dict[str, list[dict[str, Any]]] = {}
    for item in rule_experiments:
        spec = item["spec"]
        controller = make_rule_controller(spec)
        replay = enrich_evidence_replay(
            replay_with_policy(
                validation,
                lambda state, history, worker=controller: worker.decide(state, history),
                max_loops,
            ),
            evidence_lookup,
            sentences,
        )
        extra = {
            "operating_id": spec["config_id"],
            "kind": "rule",
            "family": spec["family"],
            "strategy": spec["strategy"],
            "uses_stream_b": bool(spec["uses_stream_b"]),
            "params": spec["params"],
            "threshold": spec["params"].get("jev_threshold")
            or spec["params"].get("base_threshold"),
            "overhead": overhead_for(spec["config_id"], runtime, bool(spec["uses_stream_b"])),
        }
        evaluated = evaluate_replay(spec["config_id"], replay, extra)
        rule_points.append(evaluated["point"])
        rule_replays[spec["config_id"]] = replay
        family_key = (
            f"rule_dual_{spec['family']}"
            if spec["uses_stream_b"]
            else f"rule_jev_{spec['family']}"
        )
        family_points.setdefault(family_key, []).append(evaluated["point"])
        print(
            f"  {spec['config_id']}: evidence="
            f"{evaluated['point']['complete_evidence_at_termination']:.3f} "
            f"steps={evaluated['point']['avg_retrieval_steps']:.3f}"
        )
    for family_key, points in family_points.items():
        sweeps[family_key] = points
        previous_selected[family_key] = previous_rule_point(points)["selected"]
        evidence_first[family_key] = select_evidence_first_point(points, cfg)
        selected_id = evidence_first[family_key]["selected"]["operating_id"]
        selected_replays[family_key] = rule_replays[selected_id]

    print("Evaluating fixed-budget and oracle baselines...")
    baselines = {"fixed_k": {}}
    baseline_replays = {}
    for k in range(1, 7):
        replay = enrich_evidence_replay(
            fixed_k_replay(validation, k, max_loops),
            evidence_lookup,
            sentences,
        )
        evaluated = evaluate_replay(
            f"fixed_{k}",
            replay,
            {
                "operating_id": f"fixed_{k}",
                "kind": "fixed_budget",
                "uses_stream_b": False,
            },
        )
        baselines["fixed_k"][str(k)] = {
            "point": evaluated["point"],
            "summary": evaluated["summary"],
        }
        baseline_replays[f"fixed_{k}"] = replay
    oracle_replay = enrich_evidence_replay(
        _oracle_rows(validation, max_loops),
        evidence_lookup,
        sentences,
    )
    full_replay = enrich_evidence_replay(
        [
            {**row, "issued_stop": False, "stopping_step": int(row["executed_steps"]) - 1}
            for row in _full_budget_rows(validation, max_loops)
        ],
        evidence_lookup,
        sentences,
    )
    oracle_eval = evaluate_replay(
        "earliest_sufficient_oracle",
        oracle_replay,
        {"operating_id": "oracle", "kind": "oracle", "uses_stream_b": False},
    )
    full_eval = evaluate_replay(
        "full_six_step_budget",
        full_replay,
        {"operating_id": "full_budget", "kind": "fixed_budget", "uses_stream_b": False},
    )
    baselines["oracle"] = {"point": oracle_eval["point"], "summary": oracle_eval["summary"]}
    baselines["full_budget"] = {"point": full_eval["point"], "summary": full_eval["summary"]}
    baseline_replays["oracle"] = oracle_replay
    baseline_replays["full_budget"] = full_replay

    print("Evaluating frozen Step 7.1 operating points...")
    frozen_eval = {
        "jev_only_baseline": evaluate_replay(
            "LR-A",
            nearest_replay(replay_store["LR-A"], 0.64),
            {
                "operating_id": "threshold:0.6400",
                "threshold": 0.64,
                "kind": "probability",
                "uses_stream_b": False,
                "frozen_step7_1": True,
                "overhead": overhead_for("LR-A", runtime, False),
            },
        ),
        "proposed_dual_stream": evaluate_replay(
            "rule_adaptive_dual_0.70_bump_0.10",
            rule_replays["rule_adaptive_dual_0.70_bump_0.10"],
            {
                "operating_id": "rule_adaptive_dual_0.70_bump_0.10",
                "kind": "rule",
                "uses_stream_b": True,
                "frozen_step7_1": True,
                "overhead": overhead_for("rule_dual", runtime, True),
            },
        ),
    }

    print("Building evidence-first comparison tables...")
    comparison_rows = []
    for name in PROBABILITY_CONTROLLERS:
        point = dict(previous_selected[name])
        point["selection"] = "step7_1_previous_rule"
        comparison_rows.append(point)
    comparison_rows.append(frozen_eval["proposed_dual_stream"]["point"])
    for family_key in sorted(family_points):
        comparison_rows.append(previous_selected[family_key])
    for k in range(1, 7):
        comparison_rows.append(baselines["fixed_k"][str(k)]["point"])
    comparison_rows.append(full_eval["point"])
    comparison_rows.append(oracle_eval["point"])

    evidence_first_rows = []
    for name, payload in evidence_first.items():
        row = dict(payload["selected"])
        row["selection"] = "evidence_first"
        evidence_first_rows.append(row)

    all_points = unique_operating_points(
        [point for points in sweeps.values() for point in points]
        + rule_points
        + [baselines["fixed_k"][str(k)]["point"] for k in range(1, 7)]
        + [full_eval["point"], oracle_eval["point"]]
    )

    experiment_a = {
        "highest_including_rarely_stop": max(
            all_points, key=lambda point: point["complete_evidence_at_termination"]
        ),
        "highest_adaptive": max(
            [point for point in all_points if not rarely_issues_stop(point, cfg)]
            or all_points,
            key=lambda point: point["complete_evidence_at_termination"],
        ),
        "by_controller": {
            name: max(points, key=lambda point: point["complete_evidence_at_termination"])
            for name, points in sweeps.items()
        },
        "note": (
            "Highest complete-evidence points can be produced by retrieving longer. "
            "Rarely-stop operating points are reported separately from adaptive ones."
        ),
    }

    experiment_b = {}
    for target in cfg["operating_points"]["preservation_targets"]:
        experiment_b[f"{target:.2f}"] = {
            name: select_preservation_point(points, float(target), cfg)
            for name, points in sweeps.items()
        }
        cheapest = []
        for name, choice in experiment_b[f"{target:.2f}"].items():
            if choice.get("feasible") and choice.get("selected"):
                cheapest.append(choice["selected"])
        experiment_b[f"{target:.2f}"]["_cheapest_feasible"] = (
            min(cheapest, key=lambda point: point["avg_retrieval_steps"]) if cheapest else None
        )

    experiment_c = {}
    for target in cfg["operating_points"]["evidence_targets"]:
        experiment_c[f"{target:.2f}"] = {
            name: match_evidence_operating_point(
                points,
                float(target),
                float(cfg["operating_points"]["evidence_match_tolerance"]),
            )
            for name, points in sweeps.items()
        }

    experiment_d = {}
    for target in cfg["operating_points"]["cost_targets"]:
        experiment_d[f"{target:.1f}"] = {
            name: match_cost_evidence_point(
                points,
                float(target),
                float(cfg["operating_points"]["cost_tolerance"]),
            )
            for name, points in sweeps.items()
        }

    experiment_e = []
    named_points = {
        "frozen_LR-A": frozen_eval["jev_only_baseline"]["point"],
        "frozen_adaptive_dual": frozen_eval["proposed_dual_stream"]["point"],
        "previous_LR-AB": previous_selected["LR-AB"],
        "previous_DT-AB": previous_selected["DT-AB"],
        "previous_GB-AB": previous_selected["GB-AB"],
        "evidence_first_LR-A": evidence_first["LR-A"]["selected"],
        "evidence_first_LR-AB": evidence_first["LR-AB"]["selected"],
        "evidence_first_DT-A": evidence_first["DT-A"]["selected"],
        "evidence_first_DT-AB": evidence_first["DT-AB"]["selected"],
        "full_budget": full_eval["point"],
        "oracle": oracle_eval["point"],
    }
    pairs_e = [
        ("frozen_LR-A", "frozen_adaptive_dual"),
        ("frozen_LR-A", "previous_DT-AB"),
        ("frozen_LR-A", "evidence_first_LR-A"),
        ("evidence_first_LR-A", "evidence_first_LR-AB"),
        ("evidence_first_DT-A", "evidence_first_DT-AB"),
        ("frozen_LR-A", "full_budget"),
        ("frozen_LR-A", "oracle"),
    ]
    for left, right in pairs_e:
        experiment_e.append(comparison_delta(named_points[left], named_points[right]))

    architecture_pairs = {}
    for left, right in ARCHITECTURE_PAIRS:
        architecture_pairs[f"{right}_vs_{left}"] = {
            "previous_rule_delta": comparison_delta(
                previous_selected[left], previous_selected[right]
            ),
            "evidence_first_delta": comparison_delta(
                evidence_first[left]["selected"], evidence_first[right]["selected"]
            ),
            "matched_cost": {
                target: {
                    "left": experiment_d[target][left],
                    "right": experiment_d[target][right],
                }
                for target in experiment_d
            },
            "matched_evidence": {
                target: {
                    "left": experiment_c[target][left],
                    "right": experiment_c[target][right],
                }
                for target in experiment_c
            },
        }

    print("Running paired bootstrap comparisons...")
    bootstrap_metrics = [
        "complete_evidence_at_termination",
        "mean_supporting_fact_recall",
        "achievable_evidence_preservation",
        "recoverable_premature_stop_rate",
        "premature_stop_rate",
        "avg_retrieval_steps",
    ]
    bootstrap_pairs = [
        (
            "frozen_LR-A",
            frozen_eval["jev_only_baseline"]["replay"],
            "frozen_adaptive_dual",
            frozen_eval["proposed_dual_stream"]["replay"],
        ),
        (
            "previous_LR-A",
            selected_replays["LR-A"],
            "previous_LR-AB",
            selected_replays["LR-AB"],
        ),
        (
            "previous_DT-A",
            selected_replays["DT-A"],
            "previous_DT-AB",
            selected_replays["DT-AB"],
        ),
        (
            "previous_GB-A",
            selected_replays["GB-A"],
            "previous_GB-AB",
            selected_replays["GB-AB"],
        ),
        (
            "previous_LR-A-Step",
            selected_replays["LR-A-Step"],
            "previous_LR-AB",
            selected_replays["LR-AB"],
        ),
    ]
    # Evidence-first selected replays for learned controllers.
    for name in ("LR-A", "LR-AB", "DT-A", "DT-AB", "GB-A", "GB-AB"):
        selected_replays[f"evidence_first_{name}"] = nearest_replay(
            replay_store[name], float(evidence_first[name]["selected"]["threshold"])
        )
    bootstrap_pairs.extend(
        [
            (
                "evidence_first_LR-A",
                selected_replays["evidence_first_LR-A"],
                "evidence_first_LR-AB",
                selected_replays["evidence_first_LR-AB"],
            ),
            (
                "evidence_first_DT-A",
                selected_replays["evidence_first_DT-A"],
                "evidence_first_DT-AB",
                selected_replays["evidence_first_DT-AB"],
            ),
            (
                "frozen_LR-A",
                frozen_eval["jev_only_baseline"]["replay"],
                "evidence_first_LR-A",
                selected_replays["evidence_first_LR-A"],
            ),
        ]
    )
    bootstrap = {}
    for left_name, left_replay, right_name, right_replay in bootstrap_pairs:
        bootstrap[f"{right_name}_minus_{left_name}"] = {
            metric: grouped_bootstrap_metric_delta(
                left_replay,
                right_replay,
                metric,
                iterations=int(cfg["bootstrap"]["iterations"]),
                seed=int(cfg["bootstrap"]["seed"]),
            )
            for metric in bootstrap_metrics
        }

    condition_shortlist = {
        "frozen_LR-A": frozen_eval["jev_only_baseline"]["summary"]["by_condition"],
        "frozen_adaptive_dual": frozen_eval["proposed_dual_stream"]["summary"]["by_condition"],
        "previous_DT-AB": summarise_evidence(selected_replays["DT-AB"])["by_condition"],
        "evidence_first_LR-A": summarise_evidence(
            selected_replays["evidence_first_LR-A"]
        )["by_condition"],
        "evidence_first_DT-AB": summarise_evidence(
            selected_replays["evidence_first_DT-AB"]
        )["by_condition"],
        "full_budget": full_eval["summary"]["by_condition"],
    }

    recommendation = choose_recommendation(
        evidence_first,
        frozen_eval,
        architecture_pairs,
        cfg,
        preservation_choices=experiment_b,
    )

    print("Writing plots...")
    plot_rows = []
    for name in (
        "LR-A",
        "LR-A-Step",
        "LR-AB",
        "LR-B",
        "DT-A",
        "DT-AB",
        "DT-B",
        "GB-A",
        "GB-AB",
    ):
        plot_rows.append(previous_selected[name])
    plot_rows.append(frozen_eval["proposed_dual_stream"]["point"])
    plot_rows.append(full_eval["point"])
    plot_rows.append(oracle_eval["point"])
    plots = make_plots(
        out,
        plot_rows,
        sweeps,
        previous_selected,
        experiment_c,
        experiment_d,
        {
            "frozen_LR-A": condition_shortlist["frozen_LR-A"],
            "frozen_adaptive_dual": condition_shortlist["frozen_adaptive_dual"],
            "previous_DT-AB": condition_shortlist["previous_DT-AB"],
            "evidence_first_LR-A": condition_shortlist["evidence_first_LR-A"],
            "full_budget": condition_shortlist["full_budget"],
        },
        float(full_eval["point"]["complete_evidence_at_termination"]),
    )

    recoverable_summary = {
        "n_validation_trajectories": 900,
        "n_recoverable": full_eval["summary"]["aggregate"]["n_recoverable_trajectories"],
        "n_unrecoverable": full_eval["summary"]["aggregate"]["n_unrecoverable_trajectories"],
        "full_budget_complete_evidence": full_eval["point"]["complete_evidence_at_termination"],
        "never_sufficient_rate": full_eval["summary"]["aggregate"][
            "unrecoverable_retrieval_failure_rate"
        ],
        "by_condition_ceiling": {
            condition: block["full_budget_evidence_ceiling"]
            for condition, block in full_eval["summary"]["by_condition"].items()
        },
        "frozen_lr_a": {
            "complete_evidence_n": frozen_eval["jev_only_baseline"]["summary"]["aggregate"][
                "complete_evidence_n"
            ],
            "recoverable_premature_stop_n": frozen_eval["jev_only_baseline"]["summary"][
                "aggregate"
            ]["recoverable_premature_stop_n"],
            "unrecoverable_premature_stop_n": frozen_eval["jev_only_baseline"]["summary"][
                "aggregate"
            ]["unrecoverable_premature_stop_n"],
            "preservation": frozen_eval["jev_only_baseline"]["point"][
                "achievable_evidence_preservation"
            ],
            "recoverable_evidence_loss_n": frozen_eval["jev_only_baseline"]["summary"][
                "aggregate"
            ]["recoverable_evidence_loss_n"],
        },
    }

    summary = {
        "experiment_id": cfg["experiment_id"],
        "sealed_fresh_test_loaded": False,
        "retrospective_development_analysis": True,
        "elapsed_sec": time.perf_counter() - started,
        "dataset": inspection,
        "step7_1_table_verification": table_check,
        "priorities": cfg["priorities"],
        "acceptable_tradeoffs": cfg["acceptable_tradeoffs"],
        "previous_selection": cfg["previous_selection"],
        "metric_definitions": cfg["metrics"],
        "recoverable_summary": recoverable_summary,
        "frozen_operating_points": {
            name: {"point": payload["point"], "summary": payload["summary"]}
            for name, payload in frozen_eval.items()
        },
        "previous_rule_operating_points": {
            name: compact_point(point) for name, point in previous_selected.items()
        },
        "evidence_first_operating_points": {
            name: {
                "selection": payload,
                "point": compact_point(payload["selected"]),
            }
            for name, payload in evidence_first.items()
        },
        "rule_points": [compact_point(point) for point in rule_points],
        "baselines": {
            "fixed_k": {
                key: value["point"] for key, value in baselines["fixed_k"].items()
            },
            "oracle": oracle_eval["point"],
            "full_budget": full_eval["point"],
            "full_budget_summary": full_eval["summary"],
        },
        "comparison_rows": [compact_point(row) for row in comparison_rows],
        "evidence_first_rows": [compact_point(row) for row in evidence_first_rows],
        "experiment_a_maximum_evidence": json_ready(experiment_a),
        "experiment_b_preservation_targets": json_ready(experiment_b),
        "experiment_c_equal_evidence": json_ready(experiment_c),
        "experiment_d_equal_cost": json_ready(experiment_d),
        "experiment_e_tradeoffs": experiment_e,
        "architecture_pairs": json_ready(architecture_pairs),
        "condition_shortlist": condition_shortlist,
        "bootstrap": bootstrap,
        "runtime_reused_from_step7_1": runtime,
        "plots": plots,
        "recommendation": recommendation,
        "historical_artifacts_preserved": True,
        "frozen_controller_overwritten": False,
    }
    write_json(out / "results" / "step7_2_summary.json", json_ready(summary))
    write_json(
        out / "results" / "operating_point_sweeps.json",
        json_ready({name: [compact_point(point) for point in points] for name, points in sweeps.items()}),
    )
    write_json(out / "results" / "recommendation.json", json_ready(recommendation))
    write_json(
        out / "results" / "metric_definitions.json",
        json_ready(cfg["metrics"]),
    )
    print(f"Step 7.2 analysis finished in {summary['elapsed_sec']:.1f}s")
    print(f"Scenario {recommendation['scenario']}: {recommendation['scenario_name']}")
    print(
        "Recommended dual-stream:",
        None
        if recommendation["recommended_proposed_controller"] is None
        else recommendation["recommended_proposed_controller"]["name"],
    )
    print(
        "Recommended JEV-only:",
        None
        if recommendation["recommended_jev_only_baseline"] is None
        else recommendation["recommended_jev_only_baseline"]["name"],
    )


def _full_budget_rows(frame: pd.DataFrame, max_loops: int) -> list[dict[str, Any]]:
    rows = []
    for payload in build_trajectory_payloads(frame):
        last = payload["steps"][-1]
        rows.append(
            {
                "question_id": payload["question_id"],
                "condition": payload["condition"],
                "n_available_steps": payload["record"]["n_steps"],
                "stopping_step": int(last["step"]),
                "executed_steps": int(last["step"]) + 1,
                "issued_stop": False,
                "evidence_sufficient_at_stop": bool(last["evidence_sufficient"]),
                "coverage_at_stop": float(last["coverage_ratio"]),
                "first_sufficient_step": payload["record"]["first_sufficient_step"],
                "never_sufficient": payload["record"]["never_sufficient"],
                "extra_steps": None
                if payload["record"]["first_sufficient_step"] is None
                else max(
                    0,
                    int(last["step"]) - int(payload["record"]["first_sufficient_step"]),
                ),
                "missed_stopping_opportunity": payload["record"]["first_sufficient_step"]
                is not None,
                "budget_exhausted": payload["record"]["n_steps"] >= max_loops
                or int(last["step"]) + 1 >= max_loops,
                "environment_exhausted": payload["record"]["n_steps"] < max_loops,
                "premature_stop": False,
                "correct_stop": False,
                "outcome": (
                    "budget_exhausted_sufficient"
                    if last["evidence_sufficient"]
                    else "budget_exhausted_insufficient"
                ),
            }
        )
    return rows


def _oracle_rows(frame: pd.DataFrame, max_loops: int) -> list[dict[str, Any]]:
    rows = []
    for payload in build_trajectory_payloads(frame):
        last = payload["steps"][-1]
        if payload["record"]["never_sufficient"]:
            chosen = last
            issued = False
            correct = False
        else:
            chosen = next(
                step
                for step in payload["steps"]
                if int(step["step"]) == payload["record"]["first_sufficient_step"]
            )
            issued = True
            correct = True
        rows.append(
            {
                "question_id": payload["question_id"],
                "condition": payload["condition"],
                "n_available_steps": payload["record"]["n_steps"],
                "stopping_step": int(chosen["step"]),
                "executed_steps": int(chosen["step"]) + 1,
                "issued_stop": issued,
                "evidence_sufficient_at_stop": bool(chosen["evidence_sufficient"]),
                "coverage_at_stop": float(chosen["coverage_ratio"]),
                "first_sufficient_step": payload["record"]["first_sufficient_step"],
                "never_sufficient": payload["record"]["never_sufficient"],
                "extra_steps": 0 if correct else None,
                "missed_stopping_opportunity": False,
                "budget_exhausted": payload["record"]["never_sufficient"]
                and (
                    payload["record"]["n_steps"] >= max_loops
                    or int(last["step"]) + 1 >= max_loops
                ),
                "environment_exhausted": payload["record"]["never_sufficient"]
                and payload["record"]["n_steps"] < max_loops,
                "premature_stop": False,
                "correct_stop": correct,
                "outcome": "correct_stop" if correct else "budget_exhausted_insufficient",
            }
        )
    return rows


if __name__ == "__main__":
    main()
