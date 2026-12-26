"""Validate cached JEV scores against development retrieval states.

Usage:
    python scripts/validate_jev_scores.py --pilot
    python scripts/validate_jev_scores.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, resolve_path, sha256_file, write_json
from src.jev_score_generation import (
    CONDITIONS,
    SPLITS,
    InferenceCache,
    assert_development_only,
    build_jev_input,
    load_development_question_ids,
    load_pilot_question_ids,
    load_score_config,
    output_root,
    score_paths,
    trajectory_paths,
    verify_preservation,
)
from src.semantic_verifier import jev_evidence_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate JEV score cache.")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--all", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_score_config()
    assert_development_only(cfg)
    split_ids = load_development_question_ids(cfg)
    test_ids = set(split_ids["test"])
    question_filter = set(load_pilot_question_ids(cfg)) if args.pilot else None
    splits = ["train"] if args.pilot else list(SPLITS)

    checks = []
    errors = []

    def add(name, expected, actual) -> None:
        checks.append(
            {
                "check": name,
                "expected": expected,
                "actual": actual,
                "status": "PASS" if expected == actual else "FAIL",
            }
        )

    cache = InferenceCache(cfg)
    expected_states = 0
    scored_success = 0
    failed = 0
    missing = 0
    duplicates = 0
    misaligned = 0
    leakage = 0
    historical_condition = 0
    incompatible = 0

    for split in splits:
        for condition in CONDITIONS:
            trajectories = {
                row["question_id"]: row
                for row in load_jsonl(trajectory_paths(cfg, split, condition)["trajectories"])
            }
            score_rows = load_jsonl(score_paths(cfg, split, condition)["scores"])
            input_rows = load_jsonl(score_paths(cfg, split, condition)["inputs"])
            latest_scores = {}
            for row in score_rows:
                sid = row["state_id"]
                if sid in latest_scores and latest_scores[sid].get("status") == "success" and row.get("status") == "success":
                    if latest_scores[sid].get("interpreted_score") != row.get("interpreted_score"):
                        duplicates += 1
                latest_scores[sid] = row
            latest_inputs = {row["state_id"]: row for row in input_rows}

            for qid, traj in trajectories.items():
                if question_filter is not None and qid not in question_filter:
                    continue
                if qid in test_ids:
                    leakage += 1
                if traj.get("experiment", {}).get("ranking_mechanism") == "topk_shuffle":
                    historical_condition += 1
                if condition == "ranking_degraded":
                    if traj.get("experiment", {}).get("ranking_mechanism") != "bm25_score_noise":
                        historical_condition += 1
                for step in traj["runtime"]["steps"]:
                    expected_states += 1
                    built = build_jev_input(traj, step, cfg)
                    record = latest_scores.get(built["state_id"])
                    stored_input = latest_inputs.get(built["state_id"])
                    if record is None or stored_input is None:
                        missing += 1
                        errors.append(f"missing {built['state_id']}")
                        continue
                    if record.get("status") != "success":
                        failed += 1
                        errors.append(f"failed {built['state_id']}: {record.get('error')}")
                        continue
                    scored_success += 1
                    if (
                        record.get("question_id") != qid
                        or record.get("split") != split
                        or record.get("condition") != condition
                        or int(record.get("step")) != int(step["step"])
                    ):
                        misaligned += 1
                    if record.get("input_hash") != built["input_hash"]:
                        misaligned += 1
                    if stored_input.get("paragraphs") != built["paragraphs"]:
                        misaligned += 1
                    if stored_input.get("question") != built["question"]:
                        misaligned += 1
                    if jev_evidence_sha256(stored_input["question"], stored_input["paragraphs"]) != built["input_hash"]:
                        misaligned += 1
                    blob = json.dumps(stored_input)
                    if traj["supervision"]["answer"] and traj["supervision"]["answer"] in stored_input["paragraphs"]:
                        # Answer text can appear in retrieved evidence by chance.
                        # Leakage is counted only if supervision fields were copied into the input record.
                        pass
                    for forbidden in ("answer", "supporting_facts", "evidence_sufficient", "supervision"):
                        if forbidden in stored_input:
                            leakage += 1
                    score = record.get("interpreted_score")
                    if not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
                        misaligned += 1
                    if record.get("model") != cfg["stream_a"]["expected_response_model"]:
                        incompatible += 1
                    if record.get("input_preparation_version") != cfg["input_preparation_version"]:
                        incompatible += 1
                    cached = cache.lookup_inference(built["input_hash"])
                    if cached is None:
                        missing += 1

    preservation = verify_preservation(cfg)
    add("Expected states", expected_states, scored_success + failed + missing)
    add("Missing successful scores", 0, missing)
    add("Failed states", 0, failed)
    add("Duplicate conflicting scores", 0, duplicates)
    add("Misaligned records", 0, misaligned)
    add("Gold or sealed leakage events", 0, leakage)
    add("Historical ranking-degraded usage", 0, historical_condition)
    add("Incompatible model or preprocessing", 0, incompatible)
    add("Preservation failures", 0, sum(1 for row in preservation if row["status"] != "PASS"))
    add("Successful scores", expected_states, scored_success)

    report = {
        "passed": all(item["status"] == "PASS" for item in checks),
        "mode": "pilot" if args.pilot else "all",
        "checks": checks,
        "errors": errors[:50],
        "n_errors": len(errors),
        "expected_states": expected_states,
        "scored_success": scored_success,
        "failed": failed,
        "preservation": preservation,
        "sealed_fresh_test_loaded": False,
    }
    name = "pilot_validation.json" if args.pilot else "validation.json"
    write_json(output_root(cfg) / name, report)
    print(json.dumps({"passed": report["passed"], "expected_states": expected_states, "scored_success": scored_success, "failed_checks": [c for c in checks if c["status"] != "PASS"]}, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
