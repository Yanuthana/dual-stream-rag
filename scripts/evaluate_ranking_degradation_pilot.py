"""Evaluate the Step 3.1 ranking-degradation pilot.

Reads only the training-pilot outputs. Does not load validation or sealed test.

Usage:
    python scripts/evaluate_ranking_degradation_pilot.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_config, load_jsonl, resolve_path, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ranking-degradation pilot trajectories.")
    parser.add_argument(
        "--pilot-config",
        default="data/expanded/ranking_degradation_pilot_config.yaml",
    )
    return parser.parse_args()


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def original_scores_for_step(step: dict[str, Any]) -> list[float]:
    if step.get("original_bm25_scores"):
        return [float(score) for score in step["original_bm25_scores"]]
    ranking_source = step.get("candidate_ranking", [])
    ranking = {
        item["sentence_id"]: float(item["bm25_score"])
        for item in ranking_source
    }
    scores = []
    for sentence_id, stored in zip(step["retrieved_sentence_ids"], step.get("bm25_scores", [])):
        if sentence_id in ranking:
            scores.append(ranking[sentence_id])
        else:
            scores.append(float(stored))
    return scores


def analyse_condition(
    trajectories: list[dict[str, Any]],
    normal_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n_questions = len(trajectories)
    n_states = 0
    sufficient_states = 0
    insufficient_states = 0
    reached = 0
    never = 0
    first_steps: list[float] = []
    final_coverages: list[float] = []
    failures = 0
    runtime = 0.0
    overlaps: list[float] = []
    first_step_set_differs = 0
    original_scores: list[float] = []
    delayed_vs_normal = 0
    compared_success = 0
    first_step_deltas: list[float] = []
    sufficiency_by_step: dict[str, dict[str, int]] = {}
    by_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    set_differs_any_step = 0
    retrieved_set_differs_from_normal_steps = 0
    compared_steps = 0

    for traj in trajectories:
        grouped[traj["runtime"]["question_type"]].append(traj)
        supervision = traj["supervision"]
        labels = supervision["step_labels"]
        n_states += len(labels)
        sufficient_states += sum(1 for item in labels if item["evidence_sufficient"])
        insufficient_states += sum(1 for item in labels if not item["evidence_sufficient"])
        if supervision["sufficient_evidence_reached"]:
            reached += 1
            first_steps.append(float(supervision["first_sufficient_step"]))
        else:
            never += 1
        final_coverages.append(float(supervision["final_coverage_ratio"]))
        runtime += float(traj["runtime"]["retrieval_runtime_sec"])
        if traj["runtime"]["failure"]:
            failures += 1

        for label in labels:
            key = str(label["step"])
            bucket = sufficiency_by_step.setdefault(key, {"sufficient": 0, "insufficient": 0, "n": 0})
            bucket["n"] += 1
            if label["evidence_sufficient"]:
                bucket["sufficient"] += 1
            else:
                bucket["insufficient"] += 1

        normal = normal_by_id[traj["question_id"]]
        normal_steps = normal["runtime"]["steps"]
        cond_steps = traj["runtime"]["steps"]
        question_set_differs = False
        if cond_steps and normal_steps:
            if set(cond_steps[0]["retrieved_sentence_ids"]) != set(normal_steps[0]["retrieved_sentence_ids"]):
                first_step_set_differs += 1
        for cond_step, normal_step in zip(cond_steps, normal_steps):
            compared_steps += 1
            cond_set = set(cond_step["retrieved_sentence_ids"])
            normal_set = set(normal_step["retrieved_sentence_ids"])
            union_k = max(len(normal_step["retrieved_sentence_ids"]), 1)
            overlaps.append(len(cond_set & normal_set) / union_k)
            if cond_set != normal_set:
                retrieved_set_differs_from_normal_steps += 1
                question_set_differs = True
            original_scores.extend(original_scores_for_step(cond_step))
        if question_set_differs:
            set_differs_any_step += 1

        if (
            supervision["sufficient_evidence_reached"]
            and normal["supervision"]["sufficient_evidence_reached"]
        ):
            compared_success += 1
            delta = float(supervision["first_sufficient_step"]) - float(
                normal["supervision"]["first_sufficient_step"]
            )
            first_step_deltas.append(delta)
            if delta > 0:
                delayed_vs_normal += 1

    for qtype, rows in grouped.items():
        by_type[qtype] = analyse_condition_without_normal(rows)

    return {
        "questions": n_questions,
        "retrieval_states": n_states,
        "sufficient_states": sufficient_states,
        "insufficient_states": insufficient_states,
        "questions_reaching_sufficiency": reached,
        "questions_never_reaching_sufficiency": never,
        "pct_reaching_sufficiency": (100.0 * reached / n_questions) if n_questions else 0.0,
        "pct_never_reaching_sufficiency": (100.0 * never / n_questions) if n_questions else 0.0,
        "avg_first_sufficient_step": mean(first_steps),
        "avg_final_coverage": mean(final_coverages),
        "retrieval_failures": failures,
        "retrieval_runtime_sec": runtime,
        "avg_topk_set_overlap_with_normal": mean(overlaps),
        "pct_first_step_sets_differ_from_normal": (
            100.0 * first_step_set_differs / n_questions if n_questions else 0.0
        ),
        "questions_with_any_step_set_differing_from_normal": set_differs_any_step,
        "pct_steps_with_set_differing_from_normal": (
            100.0 * retrieved_set_differs_from_normal_steps / compared_steps if compared_steps else 0.0
        ),
        "avg_original_bm25_score_of_retrieved_sentences": mean(original_scores),
        "questions_with_later_first_sufficient_step_than_normal": delayed_vs_normal,
        "questions_reaching_sufficiency_in_both": compared_success,
        "mean_first_sufficient_step_delta_vs_normal": mean(first_step_deltas),
        "sufficiency_by_step": sufficiency_by_step,
        "by_type": by_type,
    }


def analyse_condition_without_normal(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    n_questions = len(trajectories)
    reached = sum(1 for row in trajectories if row["supervision"]["sufficient_evidence_reached"])
    first_steps = [
        float(row["supervision"]["first_sufficient_step"])
        for row in trajectories
        if row["supervision"]["sufficient_evidence_reached"]
    ]
    return {
        "questions": n_questions,
        "pct_reaching_sufficiency": (100.0 * reached / n_questions) if n_questions else 0.0,
        "avg_first_sufficient_step": mean(first_steps),
        "avg_final_coverage": mean(
            [float(row["supervision"]["final_coverage_ratio"]) for row in trajectories]
        ),
    }


def main() -> None:
    args = parse_args()
    pilot_cfg = load_config(args.pilot_config)
    root = resolve_path(pilot_cfg["outputs"]["root"])
    sample = json.loads((root / "sample_question_ids.json").read_text(encoding="utf-8"))
    if sample.get("validation_loaded") or sample.get("sealed_fresh_test_loaded"):
        raise RuntimeError("Pilot sample metadata indicates forbidden data access.")

    names = list(pilot_cfg["reference_conditions"]) + [
        item["id"] for item in pilot_cfg["candidate_configurations"]
    ]
    loaded = {name: load_jsonl(root / name / "trajectories.jsonl") for name in names}
    expected_ids = sample["question_ids"]
    for name, rows in loaded.items():
        actual = [row["question_id"] for row in rows]
        if actual != expected_ids:
            raise RuntimeError(f"{name} trajectories are not aligned with the pilot sample.")

    normal_by_id = {row["question_id"]: row for row in loaded["normal"]}
    analyses = {name: analyse_condition(rows, normal_by_id) for name, rows in loaded.items()}
    result = {
        "pilot_id": pilot_cfg["pilot_id"],
        "n_questions": sample["n_questions"],
        "n_bridge": sample["n_bridge"],
        "n_comparison": sample["n_comparison"],
        "validation_loaded": False,
        "sealed_fresh_test_loaded": False,
        "analyses": analyses,
    }
    out_path = root / "pilot_evaluation.json"
    write_json(out_path, result)
    print(json.dumps({name: {
        "pct_reaching_sufficiency": analyses[name]["pct_reaching_sufficiency"],
        "avg_final_coverage": analyses[name]["avg_final_coverage"],
        "avg_first_sufficient_step": analyses[name]["avg_first_sufficient_step"],
        "pct_first_step_sets_differ_from_normal": analyses[name]["pct_first_step_sets_differ_from_normal"],
        "avg_topk_set_overlap_with_normal": analyses[name]["avg_topk_set_overlap_with_normal"],
        "avg_original_bm25_score_of_retrieved_sentences": analyses[name]["avg_original_bm25_score_of_retrieved_sentences"],
    } for name in names}, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
