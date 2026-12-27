"""Generate Step 6 Stream B candidate features for train and validation.

This script reads cached development trajectories and, when available, cached
JEV scores. It does not load the sealed fresh test, train a controller, or
call JEV.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, load_split_ids, resolve_path, write_json
from src.stream_b_features import LinguisticCache, original_bm25_scores, spacy_model_version
from src.stream_b_full_features import (
    STREAM_B_FULL_FEATURE_NAMES,
    FullStreamBFeatureExtractor,
    assert_development_split,
    assert_not_sealed_path,
    load_feasibility_config,
    output_root,
    runtime_view,
)
from src.verifier_history import VerifierHistoryExtractor

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("normal", "distractor", "ranking_degraded")
SPLITS = ("train", "validation")


def load_trajectories(cfg: dict[str, Any], split: str, condition: str) -> list[dict[str, Any]]:
    assert_development_split(split)
    path = resolve_path(cfg["trajectory_root"]) / split / condition / "trajectories.jsonl"
    assert_not_sealed_path(path)
    rows = load_jsonl(path)
    if not rows:
        raise FileNotFoundError(f"Missing trajectories at {path}")
    for row in rows:
        if row.get("split") != split:
            raise RuntimeError(f"Trajectory split mismatch in {path}")
        if row.get("condition") != condition:
            raise RuntimeError(f"Trajectory condition mismatch in {path}")
    return rows


def load_labels(cfg: dict[str, Any], split: str, condition: str) -> dict[str, dict[str, Any]]:
    path = resolve_path(cfg["trajectory_root"]) / split / condition / "labels.jsonl"
    assert_not_sealed_path(path)
    labels = {}
    for row in load_jsonl(path):
        labels[row["question_id"]] = row
    return labels


def load_scores(cfg: dict[str, Any], split: str, condition: str) -> dict[tuple[str, int], float]:
    path = resolve_path(cfg["jev_score_root"]) / split / condition / "scores.jsonl"
    assert_not_sealed_path(path)
    scores: dict[tuple[str, int], float] = {}
    if not path.exists():
        return scores
    for row in load_jsonl(path):
        if row.get("status") != "success":
            continue
        scores[(row["question_id"], int(row["step"]))] = float(row["interpreted_score"])
    return scores


def expected_ids(cfg: dict[str, Any], split: str) -> list[str]:
    ids = load_split_ids(resolve_path(cfg["data"]["split_manifest"]))
    return list(ids[split])


def main() -> None:
    cfg = load_feasibility_config()
    sealed = resolve_path(cfg["data"]["sealed_fresh_test"])
    if "sealed" not in sealed.parts:
        raise RuntimeError("Fresh-test path is not sealed.")

    split_ids = load_split_ids(resolve_path(cfg["data"]["split_manifest"]))
    test_ids = set(split_ids["test"])
    out = output_root(cfg)
    feature_dir = out / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    cache = LinguisticCache(cfg["spacy"]["model"])
    extractor = FullStreamBFeatureExtractor(cfg, cache=cache)
    started = time.perf_counter()
    summaries = []
    missing_scores = 0
    n_states = 0
    n_trajectories = 0

    for split in SPLITS:
        expected = expected_ids(cfg, split)
        expected_set = set(expected)
        if expected_set & test_ids:
            raise RuntimeError("Development split overlaps the sealed fresh test.")
        split_rows: list[dict[str, Any]] = []
        for condition in CONDITIONS:
            trajectories = load_trajectories(cfg, split, condition)
            labels = load_labels(cfg, split, condition)
            scores = load_scores(cfg, split, condition)
            found_ids = [row["question_id"] for row in trajectories]
            if set(found_ids) != expected_set or len(found_ids) != len(expected):
                missing = [qid for qid in expected if qid not in set(found_ids)]
                extra = [qid for qid in found_ids if qid not in expected_set]
                raise RuntimeError(
                    f"{split}/{condition} trajectory ids do not match the split manifest. "
                    f"missing={len(missing)} extra={len(extra)}"
                )
            if set(labels) != expected_set:
                raise RuntimeError(f"{split}/{condition} labels do not match the split manifest.")
            order = {qid: index for index, qid in enumerate(expected)}
            trajectories = sorted(trajectories, key=lambda row: order[row["question_id"]])

            for trajectory in trajectories:
                qid = trajectory["question_id"]
                history = VerifierHistoryExtractor(int(cfg["progress"]["rolling_window"]))
                extractor.reset(trajectory["runtime"]["question"])
                view = runtime_view(trajectory)
                label_steps = labels[qid]["step_labels"]
                if len(label_steps) != len(view["steps"]):
                    raise RuntimeError(f"Label/step mismatch for {split}/{condition}/{qid}")
                for step, label in zip(view["steps"], label_steps):
                    features = extractor.update(
                        step=int(step["step"]),
                        query=step.get("query") or "",
                        new_texts=list(step.get("retrieved_document_texts") or []),
                        new_sentence_ids=list(step.get("retrieved_sentence_ids") or []),
                        new_titles=list(step.get("retrieved_document_titles") or []),
                        bm25_scores=original_bm25_scores(step),
                        accumulated_texts=[
                            item.get("text") or ""
                            for item in (step.get("accumulated_sentences") or [])
                        ]
                        or ([step["accumulated_evidence"]] if step.get("accumulated_evidence") else []),
                        accumulated_sentence_ids=list(step.get("accumulated_sentence_ids") or []),
                        accumulated_titles=list(step.get("accumulated_document_titles") or []),
                        remaining_unseen_sentences=step.get("remaining_sentences_after_step"),
                    )
                    jev_score = scores.get((qid, int(step["step"])))
                    if jev_score is None:
                        missing_scores += 1
                    verifier = history.update(int(step["step"]), jev_score)
                    split_rows.append(
                        {
                            "question_id": qid,
                            "split": split,
                            "condition": condition,
                            "step": int(step["step"]),
                            "stream_b": features,
                            "jev_score": jev_score,
                            "verifier_history": verifier,
                            "label_stop": 1 if label["evidence_sufficient"] else 0,
                            "label_continue": 0 if label["evidence_sufficient"] else 1,
                            "evidence_sufficient": bool(label["evidence_sufficient"]),
                            "coverage_ratio": float(label["coverage_ratio"]),
                            "question_type": trajectory["runtime"].get("question_type"),
                        }
                    )
                    n_states += 1
                n_trajectories += 1
            summaries.append(
                {
                    "split": split,
                    "condition": condition,
                    "n_questions": len(trajectories),
                    "n_states": sum(len(row["runtime"]["steps"]) for row in trajectories),
                    "n_cached_jev_scores": len(scores),
                }
            )

        path = feature_dir / f"{split}_features.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in split_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metadata = {
        "feature_config_id": cfg["feature_config_id"],
        "feature_family_version": cfg["feature_family_version"],
        "feature_config_sha256": cfg["_config_sha256"],
        "spacy_model": cfg["spacy"]["model"],
        "spacy_model_version": spacy_model_version(cfg["spacy"]["model"]),
        "feature_names": STREAM_B_FULL_FEATURE_NAMES,
        "n_features": len(STREAM_B_FULL_FEATURE_NAMES),
        "n_trajectories": n_trajectories,
        "n_states": n_states,
        "missing_jev_scores": missing_scores,
        "jobs": summaries,
        "elapsed_sec": time.perf_counter() - started,
        "sealed_fresh_test_loaded": False,
        "controller_trained": False,
        "notes": [
            "Labels are stored for experimental analysis only.",
            "Feature values use runtime retrieval fields only.",
            "The sealed fresh-test file was not opened.",
        ],
    }
    write_json(out / "feature_manifest.json", metadata)
    print(json.dumps({k: metadata[k] for k in ("n_trajectories", "n_states", "missing_jev_scores", "elapsed_sec")}, indent=2))


if __name__ == "__main__":
    main()
