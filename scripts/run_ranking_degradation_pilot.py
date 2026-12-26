"""Run the Step 3.1 ranking-degradation pilot on 100 training questions.

This script never loads validation questions or the sealed fresh test.

Usage:
    python scripts/run_ranking_degradation_pilot.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_gold_json
from src.development_trajectories import (
    generate_trajectory,
    load_config,
    load_jsonl,
    resolve_path,
    sha256_file,
    sha256_text,
    write_json,
)
from src.ranking_degradation import POOL_SHUFFLE_MECHANISM, SCORE_NOISE_MECHANISM


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ranking-degradation training pilot.")
    parser.add_argument("--config", default="data/expanded/trajectory_config.yaml")
    parser.add_argument(
        "--pilot-config",
        default="data/expanded/ranking_degradation_pilot_config.yaml",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def select_pilot_records(train_records: list[dict], sample_cfg: dict, seed: int) -> list[dict]:
    n_bridge = int(sample_cfg["n_bridge"])
    n_comparison = int(sample_cfg["n_comparison"])

    def sort_key(record: dict) -> str:
        return sha256_text(f"{seed}:ranking_degradation_pilot_v1:{record['_id']}")

    bridges = sorted(
        [record for record in train_records if record.get("type") == "bridge"],
        key=sort_key,
    )
    comparisons = sorted(
        [record for record in train_records if record.get("type") == "comparison"],
        key=sort_key,
    )
    if len(bridges) < n_bridge or len(comparisons) < n_comparison:
        raise RuntimeError("Not enough bridge or comparison questions for the ranking pilot.")
    selected_ids = {record["_id"] for record in bridges[:n_bridge] + comparisons[:n_comparison]}
    selected = [record for record in train_records if record["_id"] in selected_ids]
    if len(selected) != int(sample_cfg["n_questions"]):
        raise RuntimeError("Pilot selection did not produce the requested number of questions.")
    return selected


def candidate_cfg(base_cfg: dict, candidate: dict) -> dict:
    cfg = deepcopy(base_cfg)
    robustness = dict(cfg["robustness"])
    robustness["ranking_mechanism_id"] = candidate["id"]
    robustness["ranking_perturbation_seed"] = int(cfg["seed"])
    robustness["preserve_original_bm25_scores"] = True
    if candidate["approach"] == "candidate_pool_ranking_perturbation":
        robustness["ranking_mechanism"] = POOL_SHUFFLE_MECHANISM
        robustness["ranking_pool_size"] = int(candidate["pool_size"])
        robustness["ranking_perturbation_prob"] = float(candidate["perturbation_prob"])
    elif candidate["approach"] == "bm25_score_perturbation":
        robustness["ranking_mechanism"] = SCORE_NOISE_MECHANISM
        robustness["ranking_noise_sigma"] = float(candidate["noise_sigma"])
    else:
        raise ValueError(f"Unknown candidate approach: {candidate['approach']}")
    cfg["robustness"] = robustness
    cfg["retrieval_config_id"] = f"expanded_dev_bm25_v1::{candidate['id']}"
    return cfg


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def subset_existing(path: Path, question_ids: list[str]) -> list[dict]:
    wanted = set(question_ids)
    rows = [row for row in load_jsonl(path) if row["question_id"] in wanted]
    by_id = {row["question_id"]: row for row in rows}
    missing = [qid for qid in question_ids if qid not in by_id]
    if missing:
        raise RuntimeError(f"Missing existing trajectories in {path}: {missing[:5]}")
    return [by_id[qid] for qid in question_ids]


def main() -> None:
    args = parse_args()
    base_cfg = load_config(args.config)
    pilot_cfg = load_config(args.pilot_config)
    train_path = resolve_path(base_cfg["data"]["train_json"])
    sealed_path = resolve_path(base_cfg["data"]["sealed_fresh_test"])
    if "sealed" in train_path.parts:
        raise PermissionError("Pilot refused a sealed training path.")
    train_records = load_gold_json(train_path)
    selected = select_pilot_records(train_records, pilot_cfg["sample"], int(pilot_cfg["seed"]))
    question_ids = [record["_id"] for record in selected]

    out_root = resolve_path(pilot_cfg["outputs"]["root"])
    out_root.mkdir(parents=True, exist_ok=True)
    sample_path = out_root / "sample_question_ids.json"
    write_json(
        sample_path,
        {
            "pilot_id": pilot_cfg["pilot_id"],
            "split": "train",
            "n_questions": len(selected),
            "n_bridge": sum(1 for record in selected if record.get("type") == "bridge"),
            "n_comparison": sum(1 for record in selected if record.get("type") == "comparison"),
            "question_ids": question_ids,
            "validation_loaded": False,
            "sealed_fresh_test_loaded": False,
            "sealed_path_configured": str(sealed_path),
        },
    )

    traj_root = resolve_path(base_cfg["outputs"]["root"]) / "train"
    reused = {}
    for condition, source_name in (
        ("normal", "normal"),
        ("distractor", "distractor"),
        ("ranking_degraded_historical", "ranking_degraded"),
    ):
        source = traj_root / source_name / "trajectories.jsonl"
        rows = subset_existing(source, question_ids)
        dest = out_root / condition / "trajectories.jsonl"
        if args.force or not dest.exists():
            write_jsonl(dest, rows)
        reused[condition] = {
            "source": str(source),
            "source_sha256": sha256_file(source),
            "n": len(rows),
            "output": str(dest),
        }

    generation = []
    for candidate in pilot_cfg["candidate_configurations"]:
        dest = out_root / candidate["id"] / "trajectories.jsonl"
        if dest.exists() and not args.force:
            existing = load_jsonl(dest)
            if [row["question_id"] for row in existing] == question_ids:
                generation.append(
                    {
                        "id": candidate["id"],
                        "generated_now": 0,
                        "already_present": len(existing),
                        "elapsed_sec": 0.0,
                        "failures": sum(1 for row in existing if row["runtime"]["failure"]),
                    }
                )
                continue
        cfg = candidate_cfg(base_cfg, candidate)
        started = time.perf_counter()
        rows = []
        failures = 0
        for record in selected:
            trajectory = generate_trajectory(
                record,
                split="train",
                condition="ranking_degraded",
                pool_records=train_records,
                cfg=cfg,
            )
            if trajectory["runtime"]["failure"]:
                failures += 1
            rows.append(trajectory)
        write_jsonl(dest, rows)
        generation.append(
            {
                "id": candidate["id"],
                "generated_now": len(rows),
                "already_present": 0,
                "elapsed_sec": time.perf_counter() - started,
                "failures": failures,
                "output": str(dest),
            }
        )
        print(
            f"{candidate['id']}: generated={len(rows)} failures={failures} "
            f"elapsed_sec={generation[-1]['elapsed_sec']:.2f}"
        )

    manifest = {
        "pilot_id": pilot_cfg["pilot_id"],
        "pilot_config": str(resolve_path(args.pilot_config)),
        "pilot_config_sha256": sha256_file(resolve_path(args.pilot_config)),
        "base_config_sha256": base_cfg["_config_sha256"],
        "train_json": str(train_path),
        "train_sha256": sha256_file(train_path),
        "n_questions": len(selected),
        "question_ids": question_ids,
        "reused_reference_trajectories": reused,
        "candidate_generation": generation,
        "validation_loaded": False,
        "sealed_fresh_test_loaded": False,
        "normal_and_distractor_regenerated": False,
    }
    write_json(out_root / "pilot_manifest.json", manifest)
    print(f"Wrote {out_root / 'pilot_manifest.json'}")


if __name__ == "__main__":
    main()
