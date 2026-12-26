"""Validate Step 3.1 ranking-degraded trajectories and preservation constraints.

Usage:
    python scripts/validate_ranking_degradation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import (
    generate_trajectory,
    label_from_accumulated_ids,
    load_config,
    load_development_records,
    load_jsonl,
    resolve_path,
    sha256_file,
    write_json,
)
from src.retriever import make_doc_id


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_ROOT = ROOT / "outputs/expanded/trajectories/historical/ranking_degraded_topk_shuffle_v1"
UNCHANGED_FILES = {
    "outputs/expanded/trajectories/train/normal/trajectories.jsonl": "37f877d499c5d3357dc7e4b1546e87393ccc9f6125b1b4b43bb74c5d82613d2d",
    "outputs/expanded/trajectories/train/normal/labels.jsonl": "fc86ea1fcac067dd1bbdce587661d8bd3a3eaca64dbba0d945f6d4e98cdb8d58",
    "outputs/expanded/trajectories/train/distractor/trajectories.jsonl": "cf3984a6ba394d6f1719644ff884605d26f8cf6703b408e0ec2a51a898a8acd4",
    "outputs/expanded/trajectories/train/distractor/labels.jsonl": "bbabc2267548ea8792ef027a1ca4762d69952762c69fad5b857f820dd30d9a39",
    "outputs/expanded/trajectories/validation/normal/trajectories.jsonl": "0c0b6fe3a91fd63670747d2beb92d35558e53802ed37fe2a4893c9bfc2a5dd4a",
    "outputs/expanded/trajectories/validation/normal/labels.jsonl": "1e62794f25468f2c4211f484e249e11efc1054c36fbdeb9085fee02745b5e300",
    "outputs/expanded/trajectories/validation/distractor/trajectories.jsonl": "6e2b81cd152c1935fb9641d7f4123b2960b8e3c527d3ee1c1ac305aaaba28627",
    "outputs/expanded/trajectories/validation/distractor/labels.jsonl": "c95039f7b61f97fd96f3f042595cefc357f6714ab4561b1bc5c2cd251563b0d9",
    "outputs/expanded/trajectories/historical/ranking_degraded_topk_shuffle_v1/train/ranking_degraded/trajectories.jsonl": "245055dacb2b9fbabdd0ff03cfea5fcdf231dcd88cb809ad32eb90f13c238da7",
    "outputs/expanded/trajectories/historical/ranking_degraded_topk_shuffle_v1/train/ranking_degraded/labels.jsonl": "4fa1d6284fe0ca54c487c895a5627b8b5765d0bb005b89eb4a86f289457499fa",
    "outputs/expanded/trajectories/historical/ranking_degraded_topk_shuffle_v1/validation/ranking_degraded/trajectories.jsonl": "8a96da0048fc25669f74ff1629b360baa5761891021ba08480de9624ca1a3f12",
    "outputs/expanded/trajectories/historical/ranking_degraded_topk_shuffle_v1/validation/ranking_degraded/labels.jsonl": "164c2dea1c0e63a008f2e5235fe4f06fe352b609689994d53f99549acfa241b9",
}


def check(name: str, expected: Any, actual: Any) -> dict[str, Any]:
    return {
        "check": name,
        "expected": expected,
        "actual": actual,
        "status": "PASS" if actual == expected else "FAIL",
    }


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def analyse(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trajectories)
    reached = 0
    first_steps = []
    coverages = []
    states = 0
    sufficient_states = 0
    failures = 0
    runtime = 0.0
    by_type: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list] = {}
    sufficiency_by_step: dict[str, dict[str, int]] = {}
    for traj in trajectories:
        grouped.setdefault(traj["runtime"]["question_type"], []).append(traj)
        supervision = traj["supervision"]
        labels = supervision["step_labels"]
        states += len(labels)
        sufficient_states += sum(1 for item in labels if item["evidence_sufficient"])
        if supervision["sufficient_evidence_reached"]:
            reached += 1
            first_steps.append(float(supervision["first_sufficient_step"]))
        coverages.append(float(supervision["final_coverage_ratio"]))
        runtime += float(traj["runtime"]["retrieval_runtime_sec"])
        if traj["runtime"]["failure"]:
            failures += 1
        for label in labels:
            bucket = sufficiency_by_step.setdefault(
                str(label["step"]), {"sufficient": 0, "insufficient": 0, "n": 0}
            )
            bucket["n"] += 1
            if label["evidence_sufficient"]:
                bucket["sufficient"] += 1
            else:
                bucket["insufficient"] += 1
    for qtype, rows in grouped.items():
        type_reached = sum(1 for row in rows if row["supervision"]["sufficient_evidence_reached"])
        type_first = [
            float(row["supervision"]["first_sufficient_step"])
            for row in rows
            if row["supervision"]["sufficient_evidence_reached"]
        ]
        by_type[qtype] = {
            "questions": len(rows),
            "pct_reaching_sufficiency": 100.0 * type_reached / len(rows),
            "avg_first_sufficient_step": mean(type_first),
            "avg_final_coverage": mean(
                [float(row["supervision"]["final_coverage_ratio"]) for row in rows]
            ),
        }
    return {
        "questions": n,
        "retrieval_states": states,
        "sufficient_states": sufficient_states,
        "insufficient_states": states - sufficient_states,
        "questions_reaching_sufficiency": reached,
        "questions_never_reaching_sufficiency": n - reached,
        "pct_reaching_sufficiency": 100.0 * reached / n if n else 0.0,
        "pct_never_reaching_sufficiency": 100.0 * (n - reached) / n if n else 0.0,
        "avg_first_sufficient_step": mean(first_steps),
        "avg_final_coverage": mean(coverages),
        "retrieval_failures": failures,
        "retrieval_runtime_sec": runtime,
        "sufficiency_by_step": sufficiency_by_step,
        "by_type": by_type,
    }


def validate_new_trajectory(traj: dict[str, Any], record: dict[str, Any], split: str) -> list[str]:
    errors = []
    qid = traj["question_id"]
    if traj.get("split") != split:
        errors.append(f"{qid}: split mismatch")
    if traj.get("condition") != "ranking_degraded":
        errors.append(f"{qid}: condition mismatch")
    if traj["experiment"].get("gold_used_for_ranking") is not False:
        errors.append(f"{qid}: gold_used_for_ranking is not false")
    if traj["experiment"].get("n_injected_distractor_passages", 0) != 0:
        errors.append(f"{qid}: ranking-degraded trajectory injected distractors")
    if traj["experiment"].get("ranking_mechanism") != "bm25_score_noise":
        errors.append(f"{qid}: unexpected ranking mechanism")
    runtime = traj["runtime"]
    if runtime.get("failure"):
        errors.append(f"{qid}: retrieval failure {runtime['failure']}")
    context_ids = {
        make_doc_id(title, sent_idx)
        for title, sentences in record["context"]
        for sent_idx, _ in enumerate(sentences)
    }
    if len(context_ids) != sum(len(sentences) for _, sentences in record["context"]):
        errors.append(f"{qid}: sentence identifier collision in original context")

    previous_ids: list[str] = []
    previous_coverage = -1.0
    original_rankings = traj["experiment"].get("original_bm25_candidate_rankings") or []
    for index, (step, label) in enumerate(zip(runtime["steps"], traj["supervision"]["step_labels"])):
        retrieved = step["retrieved_sentence_ids"]
        if len(retrieved) != len(set(retrieved)):
            errors.append(f"{qid}: repeated retrieved sentence ids at step {index}")
        if any(sentence_id not in context_ids for sentence_id in retrieved):
            errors.append(f"{qid}: retrieved id outside original context at step {index}")
        prefix = [item["sentence_id"] for item in step["candidate_ranking"][: len(retrieved)]]
        if retrieved != prefix:
            errors.append(f"{qid}: retrieved ids are not the observed ranking prefix at step {index}")
        original_scores = {
            item["sentence_id"]: float(item["bm25_score"])
            for item in (original_rankings[index] if index < len(original_rankings) else [])
        }
        for sentence_id, score in zip(retrieved, step.get("original_bm25_scores", step["bm25_scores"])):
            if sentence_id in original_scores and abs(original_scores[sentence_id] - float(score)) > 1e-12:
                errors.append(f"{qid}: original BM25 score mismatch at step {index}")
        expected_accum = previous_ids + [sid for sid in retrieved if sid not in previous_ids]
        if step["accumulated_sentence_ids"] != expected_accum:
            errors.append(f"{qid}: cumulative evidence mismatch at step {index}")
        if len(step["accumulated_sentence_ids"]) != len(set(step["accumulated_sentence_ids"])):
            errors.append(f"{qid}: repeated accumulated sentence ids at step {index}")
        rebuilt = label_from_accumulated_ids(
            step["accumulated_sentence_ids"],
            record["supporting_facts"],
            record["context"],
        )
        if rebuilt["evidence_sufficient"] != label["evidence_sufficient"]:
            errors.append(f"{qid}: incorrect sufficiency label at step {index}")
        if label["coverage_ratio"] + 1e-12 < previous_coverage:
            errors.append(f"{qid}: coverage decreased at step {index}")
        previous_coverage = label["coverage_ratio"]
        previous_ids = list(step["accumulated_sentence_ids"])
        if step["query_history"] != [item["query"] for item in runtime["steps"][: index + 1]]:
            errors.append(f"{qid}: future query information at step {index}")
    if traj["supervision"].get("forced_stop_from_budget"):
        errors.append(f"{qid}: forced STOP at budget exhaustion")
    return errors


def file_record(path: Path) -> dict[str, Any]:
    rows = load_jsonl(path) if path.suffix == ".jsonl" else None
    payload = {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    if rows is not None:
        payload["records"] = len(rows)
    return payload


def main() -> None:
    cfg = load_config("data/expanded/trajectory_config.yaml")
    records = load_development_records(cfg)
    freeze_path = ROOT / "outputs/expanded/ranking_degradation_pilot/frozen_recommendation.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    analyses: dict[str, Any] = {}
    processed = {"train": set(), "validation": set()}

    for split, split_records in (("train", records["train"]), ("validation", records["validation"])):
        path = resolve_path(cfg["outputs"]["root"]) / split / "ranking_degraded" / "trajectories.jsonl"
        labels_path = resolve_path(cfg["outputs"]["root"]) / split / "ranking_degraded" / "labels.jsonl"
        trajectories = load_jsonl(path)
        labels = load_jsonl(labels_path)
        expected_ids = [record["_id"] for record in split_records]
        actual_ids = [row["question_id"] for row in trajectories]
        if actual_ids != expected_ids:
            errors.append(f"{split}: ranking_degraded ids do not match the split order")
        if [row["question_id"] for row in labels] != actual_ids:
            errors.append(f"{split}: labels are not aligned with trajectories")
        if len(actual_ids) != len(set(actual_ids)):
            errors.append(f"{split}: duplicate ranking_degraded trajectories")
        lookup = {record["_id"]: record for record in split_records}
        for traj in trajectories:
            processed[split].add(traj["question_id"])
            record = lookup.get(traj["question_id"])
            if record is None:
                errors.append(f"{traj['question_id']}: not in {split}")
                continue
            errors.extend(validate_new_trajectory(traj, record, split))
        analyses[split] = analyse(trajectories)

    preservation = []
    preservation_ok = True
    for relative, expected in UNCHANGED_FILES.items():
        actual = sha256_file(ROOT / relative)
        ok = actual == expected
        preservation_ok = preservation_ok and ok
        preservation.append(
            {"file": relative, "expected": expected, "actual": actual, "status": "PASS" if ok else "FAIL"}
        )
        if not ok:
            errors.append(f"checksum changed: {relative}")

    prototype_ok = True
    for relative, expected in cfg["preservation"]["prototype_files"].items():
        actual = sha256_file(ROOT / relative)
        if actual != expected:
            prototype_ok = False
            errors.append(f"prototype file changed: {relative}")

    sealed_loaded = False
    try:
        from src.data_loader import load_gold_json

        load_gold_json(resolve_path(cfg["data"]["sealed_fresh_test"]))
        sealed_loaded = True
    except PermissionError:
        sealed_loaded = False

    repro_ok = True
    repro = []
    for record in records["train"][:3]:
        regenerated = generate_trajectory(
            record,
            split="train",
            condition="ranking_degraded",
            pool_records=records["train"],
            cfg=cfg,
        )
        stored = next(
            row
            for row in load_jsonl(
                resolve_path(cfg["outputs"]["root"]) / "train" / "ranking_degraded" / "trajectories.jsonl"
            )
            if row["question_id"] == record["_id"]
        )
        match = [
            step["retrieved_sentence_ids"] for step in stored["runtime"]["steps"]
        ] == [step["retrieved_sentence_ids"] for step in regenerated["runtime"]["steps"]]
        repro_ok = repro_ok and match
        repro.append({"question_id": record["_id"], "match": match})

    overlap = processed["train"] & processed["validation"]
    test_ids = set(records["test_ids"])
    checks = [
        check("Training questions processed", 1000, len(processed["train"])),
        check("Validation questions processed", 300, len(processed["validation"])),
        check("Fresh test questions processed", 0, len((processed["train"] | processed["validation"]) & test_ids)),
        check("Cross-split overlap", 0, len(overlap)),
        check("Frozen recommendation recorded before validation", True, bool(freeze.get("frozen_before_validation"))),
        check("Recommended mechanism", "bm25_score_noise", cfg["robustness"]["ranking_mechanism"]),
        check("Recommended sigma", 0.30, float(cfg["robustness"]["ranking_noise_sigma"])),
        check("Normal and distractor checksums unchanged", True, preservation_ok),
        check("Original prototype preserved", True, prototype_ok),
        check("Historical ranking-degraded files preserved", True, preservation_ok),
        check("Reproducible generation", True, repro_ok),
        check("Sealed test load refused", False, sealed_loaded),
        check("Validation errors", 0, len(errors)),
    ]
    result = {
        "passed": all(item["status"] == "PASS" for item in checks),
        "checks": checks,
        "errors": errors[:200],
        "n_errors": len(errors),
        "analyses": analyses,
        "preservation": preservation,
        "reproducibility": repro,
        "ranking_degradation_version": cfg.get("ranking_degradation_version"),
        "historical_ranking_degradation_version": cfg.get("historical_ranking_degradation_version"),
    }
    out_path = resolve_path(cfg["outputs"]["root"]) / "ranking_degradation_validation.json"
    write_json(out_path, result)

    root = resolve_path(cfg["outputs"]["root"])
    manifest = {
        "retrieval_config_id": cfg["retrieval_config_id"],
        "ranking_degradation_version": cfg.get("ranking_degradation_version"),
        "historical_ranking_degradation_version": cfg.get("historical_ranking_degradation_version"),
        "config_sha256": cfg["_config_sha256"],
        "seed": cfg["seed"],
        "conditions": cfg["conditions"],
        "splits": {"train": 1000, "validation": 300},
        "fresh_test_processed": 0,
        "sealed_fresh_test_loaded": False,
        "normal_and_distractor_unchanged": preservation_ok,
        "historical_ranking_degraded_root": str(HISTORICAL_ROOT.relative_to(ROOT)),
        "files": {
            "train": {},
            "validation": {},
        },
        "validation": "outputs/expanded/trajectories/ranking_degradation_validation.json",
        "previous_step3_validation": "outputs/expanded/trajectories/validation.json",
    }
    for split in ("train", "validation"):
        for condition in cfg["conditions"]:
            manifest["files"][split][condition] = {
                "trajectories.jsonl": file_record(root / split / condition / "trajectories.jsonl"),
                "labels.jsonl": file_record(root / split / condition / "labels.jsonl"),
            }
    write_json(root / "manifest.json", manifest)

    print(json.dumps({"passed": result["passed"], "n_errors": result["n_errors"]}, indent=2))
    for item in checks:
        print(f"{item['status']:4}  {item['check']}: expected={item['expected']} actual={item['actual']}")
    if errors:
        print("First errors:")
        for error in errors[:20]:
            print(" ", error)
    print(f"Wrote {out_path}")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
