"""Verify expanded development trajectories before JEV scoring.

Usage:
    python scripts/verify_jev_trajectories.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, resolve_path, sha256_file, write_json
from src.jev_score_generation import (
    CONDITIONS,
    SPLITS,
    assert_development_only,
    build_jev_input,
    load_development_question_ids,
    load_score_config,
    output_root,
    trajectory_paths,
    verify_preservation,
)


def main() -> None:
    cfg = load_score_config()
    assert_development_only(cfg)
    split_ids = load_development_question_ids(cfg)
    test_ids = set(split_ids["test"])
    manifest = json.loads(resolve_path(cfg["trajectory_manifest"]).read_text(encoding="utf-8"))
    latest_validation = json.loads(
        resolve_path(cfg["latest_trajectory_validation"]).read_text(encoding="utf-8")
    )

    checks = []
    analyses = {}
    unique_hashes = set()
    total_states = 0

    def _jsonable(value):
        if isinstance(value, set):
            return sorted(str(item) for item in value)
        return value

    def add(name: str, expected, actual) -> None:
        checks.append(
            {
                "check": name,
                "expected": _jsonable(expected),
                "actual": _jsonable(actual),
                "status": "PASS" if expected == actual else "FAIL",
            }
        )

    add("Latest trajectory validation passed", True, bool(latest_validation.get("passed")))
    add("Manifest ranking version", cfg["ranking_degradation_version"], manifest.get("ranking_degradation_version"))
    add("Fresh test processed", 0, manifest.get("fresh_test_processed"))
    add("Sealed fresh test loaded", False, manifest.get("sealed_fresh_test_loaded"))
    add("Normal and distractor unchanged", True, manifest.get("normal_and_distractor_unchanged"))

    historical_root = resolve_path(cfg["historical_ranking_root"])
    add("Historical ranking-degraded archive present", True, historical_root.exists())

    for split in SPLITS:
        expected_n = cfg["expected_questions"][split]
        for condition in CONDITIONS:
            paths = trajectory_paths(cfg, split, condition)
            trajectories = load_jsonl(paths["trajectories"])
            labels = load_jsonl(paths["labels"])
            qids = [row["question_id"] for row in trajectories]
            n_states = 0
            n_success_labels = 0
            mechanisms = set()
            retrieval_ids = set()
            leaked_test = 0
            input_errors = 0
            for traj, label in zip(trajectories, labels):
                if traj["question_id"] in test_ids:
                    leaked_test += 1
                if traj["question_id"] != label["question_id"]:
                    input_errors += 1
                retrieval_ids.add(traj.get("retrieval_config_id"))
                mechanisms.add(traj.get("experiment", {}).get("ranking_mechanism"))
                if len(traj["runtime"]["steps"]) != len(label["step_labels"]):
                    input_errors += 1
                for step in traj["runtime"]["steps"]:
                    n_states += 1
                    try:
                        built = build_jev_input(traj, step, cfg)
                        unique_hashes.add(built["input_hash"])
                    except Exception:
                        input_errors += 1
                n_success_labels += sum(
                    1 for item in label["step_labels"] if "evidence_sufficient" in item
                )
            total_states += n_states
            analyses[f"{split}/{condition}"] = {
                "questions": len(qids),
                "unique_questions": len(set(qids)),
                "labels": len(labels),
                "states": n_states,
                "labelled_states": n_success_labels,
                "retrieval_config_ids": sorted(retrieval_ids),
                "ranking_mechanisms": sorted(str(item) for item in mechanisms),
                "trajectory_sha256": sha256_file(paths["trajectories"]),
                "labels_sha256": sha256_file(paths["labels"]),
            }
            add(f"{split}/{condition} questions", expected_n, len(set(qids)))
            add(f"{split}/{condition} labels", expected_n, len(labels))
            add(f"{split}/{condition} sealed ids", 0, leaked_test)
            add(f"{split}/{condition} input construction errors", 0, input_errors)
            expected_sha = manifest["files"][split][condition]["trajectories.jsonl"]["sha256"]
            add(
                f"{split}/{condition} trajectory checksum",
                expected_sha,
                sha256_file(paths["trajectories"]),
            )
            if condition == "ranking_degraded":
                add(f"{split}/{condition} mechanism", {"bm25_score_noise"}, mechanisms)
                hist_path = historical_root / split / "ranking_degraded" / "trajectories.jsonl"
                add(
                    f"{split}/{condition} differs from historical shuffle file",
                    True,
                    sha256_file(hist_path) != sha256_file(paths["trajectories"]),
                )
            else:
                add(f"{split}/{condition} ranking mechanism unused", {None}, mechanisms)

    preservation = verify_preservation(cfg)
    add("Preservation failures", 0, sum(1 for row in preservation if row["status"] != "PASS"))

    report = {
        "passed": all(item["status"] == "PASS" for item in checks),
        "checks": checks,
        "analyses": analyses,
        "total_retrieval_states": total_states,
        "unique_jev_inputs": len(unique_hashes),
        "score_config_id": cfg["score_config_id"],
        "score_config_sha256": cfg["_score_config_sha256"],
        "preservation": preservation,
        "sealed_fresh_test_loaded": False,
    }
    out = output_root(cfg) / "trajectory_verification.json"
    write_json(out, report)
    print(json.dumps({"passed": report["passed"], "total_retrieval_states": total_states, "unique_jev_inputs": len(unique_hashes), "failed_checks": [c for c in checks if c["status"] != "PASS"]}, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
