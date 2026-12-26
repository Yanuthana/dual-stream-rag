"""Validate expanded-dataset development retrieval trajectories.

Usage:
    python scripts/validate_development_trajectories.py --pilot
    python scripts/validate_development_trajectories.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import (
    CONDITIONS,
    RUNTIME_FORBIDDEN_KEYS,
    generate_trajectory,
    label_from_accumulated_ids,
    load_config,
    load_development_records,
    load_jsonl,
    resolve_path,
    select_pilot_records,
    sha256_file,
    trajectory_output_paths,
    write_json,
)
from src.retriever import make_doc_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate development retrieval trajectories.")
    parser.add_argument("--config", default="data/expanded/trajectory_config.yaml")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--reproducibility-n", type=int, default=3)
    return parser.parse_args()


def check(name: str, expected: Any, actual: Any) -> dict[str, Any]:
    status = "PASS" if actual == expected else "FAIL"
    return {
        "check": name,
        "expected": expected,
        "actual": actual,
        "status": status,
    }


def runtime_has_forbidden_keys(payload: Any) -> int:
    found = 0

    def walk(value: Any) -> None:
        nonlocal found
        if isinstance(value, dict):
            for key, child in value.items():
                if key in RUNTIME_FORBIDDEN_KEYS:
                    found += 1
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(payload)
    return found


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def analyse_group(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    n_questions = len({row["question_id"] for row in trajectories})
    n_states = 0
    n_sufficient_states = 0
    n_insufficient_states = 0
    reached = 0
    never = 0
    first_steps: list[float] = []
    final_coverages: list[float] = []
    lengths: list[float] = []
    runtime = 0.0
    failures = 0
    budget_exhausted = 0
    environment_exhausted = 0
    by_type: dict[str, dict[str, Any]] = {}

    grouped_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for traj in trajectories:
        grouped_type[traj["runtime"]["question_type"]].append(traj)
        supervision = traj["supervision"]
        labels = supervision["step_labels"]
        n_states += len(labels)
        n_sufficient_states += sum(1 for item in labels if item["evidence_sufficient"])
        n_insufficient_states += sum(1 for item in labels if not item["evidence_sufficient"])
        if supervision["sufficient_evidence_reached"]:
            reached += 1
            first_steps.append(float(supervision["first_sufficient_step"]))
        else:
            never += 1
        final_coverages.append(float(supervision["final_coverage_ratio"]))
        lengths.append(float(traj["runtime"]["n_steps"]))
        runtime += float(traj["runtime"]["retrieval_runtime_sec"])
        if traj["runtime"]["failure"]:
            failures += 1
        if supervision["budget_exhausted"]:
            budget_exhausted += 1
        if supervision["environment_exhausted"]:
            environment_exhausted += 1

    for qtype, rows in grouped_type.items():
        by_type[qtype] = analyse_group_without_types(rows)

    return {
        "questions": n_questions,
        "trajectories": len(trajectories),
        "retrieval_states": n_states,
        "sufficient_states": n_sufficient_states,
        "insufficient_states": n_insufficient_states,
        "questions_reaching_sufficiency": reached,
        "questions_never_reaching_sufficiency": never,
        "pct_reaching_sufficiency": (100.0 * reached / n_questions) if n_questions else 0.0,
        "pct_never_reaching_sufficiency": (100.0 * never / n_questions) if n_questions else 0.0,
        "avg_first_sufficient_step": mean(first_steps),
        "avg_final_coverage": mean(final_coverages),
        "avg_trajectory_length": mean(lengths),
        "retrieval_runtime_sec": runtime,
        "retrieval_failures": failures,
        "budget_exhausted": budget_exhausted,
        "environment_exhausted": environment_exhausted,
        "by_type": by_type,
    }


def analyse_group_without_types(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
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
        "avg_trajectory_length": mean(
            [float(row["runtime"]["n_steps"]) for row in trajectories]
        ),
    }


def validate_trajectory(
    traj: dict[str, Any],
    record: dict[str, Any],
    *,
    split: str,
    condition: str,
    max_loops: int,
) -> list[str]:
    errors: list[str] = []
    qid = traj.get("question_id")
    if qid != record["_id"]:
        errors.append(f"{qid}: question id mismatch")
    if traj.get("split") != split:
        errors.append(f"{qid}: split {traj.get('split')} != {split}")
    if traj.get("condition") != condition:
        errors.append(f"{qid}: condition mismatch")
    if record.get("experimental_split") != split:
        errors.append(f"{qid}: record experimental_split mismatch")

    runtime = traj["runtime"]
    supervision = traj["supervision"]
    steps = runtime["steps"]
    labels = supervision["step_labels"]
    if len(steps) != len(labels):
        errors.append(f"{qid}: step/label length mismatch")
        return errors
    if runtime["n_steps"] != len(steps):
        errors.append(f"{qid}: n_steps mismatch")
    if runtime_has_forbidden_keys(runtime):
        errors.append(f"{qid}: runtime contains supervision-only keys")
    if runtime.get("question") != record["question"]:
        errors.append(f"{qid}: runtime question text mismatch")

    if runtime["termination_reason"] not in {
        "budget_exhausted",
        "environment_exhausted",
        "retrieval_failure",
    }:
        errors.append(f"{qid}: invalid termination reason")
    if runtime["termination_reason"] != "retrieval_failure":
        if len(steps) > max_loops:
            errors.append(f"{qid}: more steps than max_loops")
        if runtime["termination_reason"] == "budget_exhausted" and len(steps) != max_loops:
            errors.append(f"{qid}: budget_exhausted without completing max_loops")
        if not steps:
            errors.append(f"{qid}: empty trajectory without recorded failure")

    previous_ids: list[str] = []
    previous_coverage = -1.0
    first_sufficient = None
    context_ids = {
        make_doc_id(title, sent_idx)
        for title, sentences in record["context"]
        for sent_idx, _ in enumerate(sentences)
    }

    for index, (step, label) in enumerate(zip(steps, labels)):
        if step["step"] != index or label["step"] != index:
            errors.append(f"{qid}: invalid step ordering at {index}")
        if step["query_history"] != [item["query"] for item in steps[: index + 1]]:
            errors.append(f"{qid}: query history is not prefix-consistent at step {index}")
        retrieved_ids = step["retrieved_sentence_ids"]
        if retrieved_ids != [item["sentence_id"] for item in step["retrieved_sentences"]]:
            errors.append(f"{qid}: retrieved sentence payload mismatch at step {index}")
        if len(step["bm25_scores"]) != len(retrieved_ids):
            errors.append(f"{qid}: score count mismatch at step {index}")
        newly = step["newly_retrieved_sentence_ids"]
        expected_accum = previous_ids + [sid for sid in retrieved_ids if sid not in previous_ids]
        if step["previously_accumulated_sentence_ids"] != previous_ids:
            errors.append(f"{qid}: previous accumulated ids mismatch at step {index}")
        if step["accumulated_sentence_ids"] != expected_accum:
            errors.append(f"{qid}: cumulative evidence mismatch at step {index}")
        if step["newly_added_sentence_ids"] != newly:
            errors.append(f"{qid}: newly added evidence mismatch at step {index}")
        if step["evidence_ordering"] != step["accumulated_sentence_ids"]:
            errors.append(f"{qid}: evidence ordering mismatch at step {index}")

        rebuilt = label_from_accumulated_ids(
            step["accumulated_sentence_ids"],
            record["supporting_facts"],
            record["context"],
        )
        if rebuilt["evidence_sufficient"] != label["evidence_sufficient"]:
            errors.append(f"{qid}: label mismatch at step {index}")
        if rebuilt["retrieved_supporting_facts"] != label["retrieved_supporting_facts"]:
            errors.append(f"{qid}: retrieved supporting-fact count mismatch at step {index}")
        if rebuilt["missing_supporting_facts"] != label["missing_supporting_facts"]:
            errors.append(f"{qid}: missing supporting-fact count mismatch at step {index}")
        if abs(rebuilt["coverage_ratio"] - label["coverage_ratio"]) > 1e-12:
            errors.append(f"{qid}: coverage mismatch at step {index}")
        expected_gt = "STOP" if rebuilt["evidence_sufficient"] else "CONTINUE"
        if label["ground_truth_label"] != expected_gt:
            errors.append(f"{qid}: ground-truth label name mismatch at step {index}")
        if label["coverage_ratio"] + 1e-12 < previous_coverage:
            errors.append(f"{qid}: supporting-fact coverage decreased at step {index}")
        previous_coverage = label["coverage_ratio"]
        if label["evidence_sufficient"] and first_sufficient is None:
            first_sufficient = index
        if bool(label["is_first_sufficient_state"]) != (first_sufficient == index and label["evidence_sufficient"]):
            errors.append(f"{qid}: first sufficient flag mismatch at step {index}")

        for fact in record["supporting_facts"]:
            title, sent_idx = fact
            sentence_id = make_doc_id(title, int(sent_idx))
            if sentence_id not in context_ids:
                errors.append(f"{qid}: supporting fact {fact} is not in original context")
            covered = sentence_id in step["accumulated_sentence_ids"]
            listed = [title, int(sent_idx)] in label["covered_facts"]
            if covered != listed:
                errors.append(f"{qid}: supporting fact coverage disagrees with ids at step {index}")

        previous_ids = list(step["accumulated_sentence_ids"])

        # Future-information check: accumulated ids at t must be a subset of
        # retrieved ids from steps 0..t, never from later steps.
        seen_so_far = []
        for earlier in steps[: index + 1]:
            for sentence_id in earlier["retrieved_sentence_ids"]:
                if sentence_id not in seen_so_far:
                    seen_so_far.append(sentence_id)
        if step["accumulated_sentence_ids"] != seen_so_far:
            errors.append(f"{qid}: accumulated evidence uses non-prefix retrieval at step {index}")

    if supervision["first_sufficient_step"] != first_sufficient:
        errors.append(f"{qid}: first sufficient step mismatch")
    if supervision["sufficient_evidence_reached"] != (first_sufficient is not None):
        errors.append(f"{qid}: sufficient-evidence flag mismatch")
    if supervision["forced_stop_from_budget"]:
        errors.append(f"{qid}: forced STOP from budget exhaustion")
    if (
        supervision["budget_exhausted"]
        and not supervision["sufficient_evidence_reached"]
        and labels
        and labels[-1]["evidence_sufficient"]
    ):
        errors.append(f"{qid}: final budget step labelled sufficient without coverage")
    if labels and abs(supervision["final_coverage_ratio"] - labels[-1]["coverage_ratio"]) > 1e-12:
        errors.append(f"{qid}: final coverage mismatch")
    if traj["experiment"]["controller_consulted"]:
        errors.append(f"{qid}: controller was consulted")
    if traj["experiment"]["stopped_on_sufficiency"]:
        errors.append(f"{qid}: trajectory stopped on sufficiency")
    if (
        runtime["termination_reason"] == "budget_exhausted"
        and supervision["sufficient_evidence_reached"]
        and first_sufficient is not None
        and first_sufficient < max_loops - 1
        and len(steps) != max_loops
    ):
        errors.append(f"{qid}: controller-style early termination after sufficiency")
    return errors


def collect_split_condition(
    cfg: dict[str, Any],
    split: str,
    condition: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths = trajectory_output_paths(cfg, split, condition)
    return load_jsonl(paths["trajectories"]), load_jsonl(paths["labels"])


def validate(cfg: dict[str, Any], *, pilot: bool, reproducibility_n: int) -> dict[str, Any]:
    records = load_development_records(cfg)
    max_loops = int(cfg["retrieval"]["max_loops"])
    test_ids = set(records["test_ids"])
    train_by_id = {record["_id"]: record for record in records["train"]}
    val_by_id = {record["_id"]: record for record in records["validation"]}

    if pilot:
        expected = {
            "train": select_pilot_records(
                records["train"],
                n_bridge=int(cfg["pilot"]["n_bridge"]),
                n_comparison=int(cfg["pilot"]["n_comparison"]),
            ),
            "validation": [],
        }
        splits = ["train"]
    else:
        expected = {"train": records["train"], "validation": records["validation"]}
        splits = ["train", "validation"]

    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    analyses: dict[str, Any] = {}
    processed_ids: set[str] = set()
    train_processed: set[str] = set()
    val_processed: set[str] = set()
    duplicate_trajectories = 0
    invalid_labels = 0
    early_terminations = 0
    future_leaks = 0
    coverage_decreases = 0
    missing_records = 0
    substring_disagreements = 0
    labelled_states = 0

    for split in splits:
        analyses[split] = {}
        split_ids = set()
        for condition in CONDITIONS:
            trajectories, labels = collect_split_condition(cfg, split, condition)
            expected_records = expected[split]
            expected_ids = [record["_id"] for record in expected_records]
            actual_ids = [row["question_id"] for row in trajectories]
            if len(actual_ids) != len(set(actual_ids)):
                duplicate_trajectories += len(actual_ids) - len(set(actual_ids))
            if actual_ids != expected_ids and set(actual_ids) == set(expected_ids):
                # Order may differ if a resumed run appended later; uniqueness still required.
                pass
            missing = [qid for qid in expected_ids if qid not in set(actual_ids)]
            extra = [qid for qid in actual_ids if qid not in set(expected_ids)]
            missing_records += len(missing) + len(extra)
            if missing or extra:
                errors.append(
                    f"{split}/{condition}: missing={len(missing)} extra={len(extra)}"
                )

            label_ids = [row["question_id"] for row in labels]
            if label_ids != actual_ids:
                errors.append(f"{split}/{condition}: labels.jsonl is not aligned with trajectories")

            record_lookup = train_by_id if split == "train" else val_by_id
            for traj in trajectories:
                processed_ids.add(traj["question_id"])
                split_ids.add(traj["question_id"])
                record = record_lookup.get(traj["question_id"])
                if record is None:
                    errors.append(f"{traj['question_id']}: not in {split} records")
                    continue
                traj_errors = validate_trajectory(
                    traj,
                    record,
                    split=split,
                    condition=condition,
                    max_loops=max_loops,
                )
                for item in traj_errors:
                    errors.append(f"{split}/{condition}: {item}")
                    if "label mismatch" in item or "ground-truth" in item:
                        invalid_labels += 1
                    if "early termination" in item:
                        early_terminations += 1
                    if "non-prefix" in item or "query history" in item:
                        future_leaks += 1
                    if "coverage decreased" in item:
                        coverage_decreases += 1
                for label in traj["supervision"]["step_labels"]:
                    labelled_states += 1
                    if label.get("id_and_substring_labels_agree") is False:
                        substring_disagreements += 1

            analyses[split][condition] = analyse_group(trajectories)

        if split == "train":
            train_processed = split_ids
        else:
            val_processed = split_ids

    preservation = []
    preservation_ok = True
    for relative, expected_hash in cfg["preservation"]["prototype_files"].items():
        path = ROOT_FILE(relative)
        actual_hash = sha256_file(path) if path.exists() else None
        ok = actual_hash == expected_hash
        preservation_ok = preservation_ok and ok
        preservation.append(
            {
                "file": relative,
                "expected": expected_hash,
                "actual": actual_hash,
                "status": "PASS" if ok else "FAIL",
            }
        )

    sealed_path = resolve_path(cfg["data"]["sealed_fresh_test"])
    sealed_loaded = False
    try:
        from src.data_loader import load_gold_json

        load_gold_json(sealed_path)
        sealed_loaded = True
    except PermissionError:
        sealed_loaded = False

    # Reproducibility: regenerate a few trajectories and compare retrieval ids.
    repro_ok = True
    repro_details = []
    if not pilot:
        sample_records = records["train"][:reproducibility_n]
        sample_split = "train"
        pool = records["train"]
    else:
        sample_records = expected["train"][: min(reproducibility_n, len(expected["train"]))]
        sample_split = "train"
        pool = records["train"]
    stored = {
        (row["question_id"], row["condition"]): row
        for condition in CONDITIONS
        for row in collect_split_condition(cfg, sample_split, condition)[0]
    }
    for record in sample_records:
        for condition in CONDITIONS:
            regenerated = generate_trajectory(
                record,
                split=sample_split,
                condition=condition,
                pool_records=pool,
                cfg=cfg,
            )
            original = stored.get((record["_id"], condition))
            if original is None:
                repro_ok = False
                repro_details.append(f"missing stored trajectory {record['_id']} {condition}")
                continue
            original_ids = [
                step["retrieved_sentence_ids"] for step in original["runtime"]["steps"]
            ]
            new_ids = [
                step["retrieved_sentence_ids"] for step in regenerated["runtime"]["steps"]
            ]
            original_labels = [
                step["ground_truth_label"] for step in original["supervision"]["step_labels"]
            ]
            new_labels = [
                step["ground_truth_label"] for step in regenerated["supervision"]["step_labels"]
            ]
            match = original_ids == new_ids and original_labels == new_labels
            repro_ok = repro_ok and match
            repro_details.append(
                {
                    "question_id": record["_id"],
                    "condition": condition,
                    "match": match,
                }
            )

    expected_train_n = len(expected["train"])
    expected_val_n = 0 if pilot else len(expected["validation"])
    checks.extend(
        [
            check("Training questions processed", expected_train_n, len(train_processed)),
            check("Validation questions processed", expected_val_n, len(val_processed) if not pilot else 0),
            check("Fresh test questions processed", 0, len(processed_ids & test_ids)),
            check("Cross-split overlap", 0, len(train_processed & val_processed)),
            check("Duplicate trajectories", 0, duplicate_trajectories),
            check("Invalid ground-truth labels", 0, invalid_labels),
            check("Controller-based early termination", 0, early_terminations),
            check("Original prototype preserved", True, preservation_ok),
            check("Reproducible generation", True, repro_ok),
            check("Missing or extra trajectory records", 0, missing_records),
            check("Future information in current states", 0, future_leaks),
            check("Coverage decreases", 0, coverage_decreases),
            check("Sealed test load refused", False, sealed_loaded),
            check("Validation errors", 0, len(errors)),
        ]
    )

    result = {
        "pilot": pilot,
        "checks": checks,
        "errors": errors[:200],
        "n_errors": len(errors),
        "analyses": analyses,
        "preservation": preservation,
        "reproducibility": repro_details,
        "substring_label_disagreements": substring_disagreements,
        "labelled_states": labelled_states,
        "passed": all(item["status"] == "PASS" for item in checks),
    }
    return result


def ROOT_FILE(relative: str) -> Path:
    from src.development_trajectories import ROOT

    return ROOT / relative


def main() -> None:
    args = parse_args()
    if not args.pilot and not args.all:
        raise SystemExit("Specify --pilot or --all.")
    cfg = load_config(args.config)
    result = validate(cfg, pilot=args.pilot, reproducibility_n=args.reproducibility_n)
    out_name = "pilot_validation.json" if args.pilot else "validation.json"
    out_path = resolve_path(cfg["outputs"]["root"]) / out_name
    write_json(out_path, result)
    print(json.dumps({"passed": result["passed"], "n_errors": result["n_errors"]}, indent=2))
    for item in result["checks"]:
        print(
            f"{item['status']:4}  {item['check']}: expected={item['expected']} actual={item['actual']}"
        )
    if result["errors"]:
        print("First errors:")
        for error in result["errors"][:20]:
            print(" ", error)
    print(f"Wrote {out_path}")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
