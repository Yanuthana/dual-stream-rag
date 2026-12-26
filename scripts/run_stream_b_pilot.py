"""Run the Step 5 Stream B implementation pilot on 50 training questions.

This script extracts candidate features, checks leakage and determinism, and
measures latency. It does not train a controller, select features, or read
validation or sealed-test questions.
"""

from __future__ import annotations

import json
import math
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import (
    load_gold_json,
    load_jsonl,
    select_pilot_records,
    write_json,
)
from src.stream_b_features import (
    FEATURE_GROUPS,
    STREAM_B_FEATURE_NAMES,
    LinguisticCache,
    StreamBFeatureExtractor,
    assert_not_validation_or_sealed,
    assert_training_only,
    extract_trajectory_features,
    load_feature_config,
    original_bm25_scores,
    output_root,
    runtime_prefix,
    spacy_model_version,
)
from src.verifier_history import VERIFIER_HISTORY_FEATURE_NAMES, VerifierHistoryExtractor

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("normal", "distractor", "ranking_degraded")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * (q / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def std(values: list[float]) -> float | None:
    if not values:
        return None
    avg = mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))


def load_train_trajectories(cfg: dict[str, Any], condition: str, question_ids: set[str]) -> list[dict[str, Any]]:
    path = Path(cfg["trajectory_root"]) / "train" / condition / "trajectories.jsonl"
    if not path.is_absolute():
        path = ROOT / path
    assert_not_validation_or_sealed(path)
    rows = []
    for row in load_jsonl(path):
        if row["question_id"] in question_ids:
            if row.get("split") != "train":
                raise RuntimeError("Pilot trajectory is not from the training split.")
            rows.append(row)
    if len(rows) != len(question_ids):
        raise RuntimeError(
            f"Expected {len(question_ids)} {condition} training trajectories, found {len(rows)}."
        )
    return rows


def load_train_scores(cfg: dict[str, Any], condition: str, question_ids: set[str]) -> dict[tuple[str, int], float]:
    path = Path(cfg["jev_score_root"]) / "train" / condition / "scores.jsonl"
    if not path.is_absolute():
        path = ROOT / path
    assert_not_validation_or_sealed(path)
    scores = {}
    for row in load_jsonl(path):
        if row["question_id"] not in question_ids:
            continue
        if row.get("status") != "success":
            continue
        scores[(row["question_id"], int(row["step"]))] = float(row["interpreted_score"])
    return scores


def load_train_labels(cfg: dict[str, Any], condition: str, question_ids: set[str]) -> dict[str, dict[str, Any]]:
    path = Path(cfg["trajectory_root"]) / "train" / condition / "labels.jsonl"
    if not path.is_absolute():
        path = ROOT / path
    assert_not_validation_or_sealed(path)
    labels = {}
    for row in load_jsonl(path):
        if row["question_id"] in question_ids:
            labels[row["question_id"]] = row
    return labels


def rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes.
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def invalid_counts(rows: list[dict[str, Any]], family: str, names: list[str]) -> dict[str, int]:
    missing = 0
    nan = 0
    inf = 0
    for row in rows:
        payload = row[family]
        for name in names:
            if name not in payload:
                missing += 1
                continue
            value = payload[name]
            if value is None:
                missing += 1
            elif isinstance(value, float) and math.isnan(value):
                nan += 1
            elif isinstance(value, float) and math.isinf(value):
                inf += 1
    return {"missing": missing, "nan": nan, "inf": inf}


def feature_stats(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats = []
    for name in STREAM_B_FEATURE_NAMES:
        values = [float(row["stream_b"][name]) for row in rows]
        stats.append(
            {
                "feature": name,
                "group": FEATURE_GROUPS[name],
                "n": len(values),
                "mean": mean(values),
                "std": std(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "n_unique": len(set(values)),
                "constant": len(set(values)) <= 1,
            }
        )
    for name in VERIFIER_HISTORY_FEATURE_NAMES:
        values = [float(row["verifier_history"][name]) for row in rows]
        stats.append(
            {
                "feature": name,
                "group": "verifier_history",
                "n": len(values),
                "mean": mean(values),
                "std": std(values),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "n_unique": len(set(values)),
                "constant": len(set(values)) <= 1,
            }
        )
    step_values = [float(row["step_index"]["retrieval_step"]) for row in rows]
    stats.append(
        {
            "feature": "retrieval_step",
            "group": "step_index",
            "n": len(step_values),
            "mean": mean(step_values),
            "std": std(step_values),
            "min": min(step_values) if step_values else None,
            "max": max(step_values) if step_values else None,
            "n_unique": len(set(step_values)),
            "constant": len(set(step_values)) <= 1,
        }
    )
    return stats


def check_first_step(rows: list[dict[str, Any]]) -> list[str]:
    errors = []
    for row in rows:
        if row["step"] != 0:
            continue
        features = row["stream_b"]
        history = row["verifier_history"]
        if features["entity_overlap_new_vs_previous"] != 0.0:
            errors.append("first-step entity overlap was not 0")
        if features["lexical_max_similarity_to_previous"] != 0.0:
            errors.append("first-step lexical similarity was not 0")
        if features["bm25_mean_delta"] != 0.0:
            errors.append("first-step BM25 delta was not 0")
        if history["verifier_has_previous"] != 0.0:
            errors.append("first-step verifier_has_previous was not 0")
        if history["verifier_prev_score"] != 0.0:
            errors.append("first-step verifier_prev_score was not 0")
    return errors


def prefix_consistency_sample(
    trajectories: list[dict[str, Any]],
    extractor: StreamBFeatureExtractor,
    n_trajectories: int = 6,
) -> dict[str, Any]:
    checked = 0
    mismatches = 0
    for trajectory in trajectories[:n_trajectories]:
        full = extract_trajectory_features(trajectory, extractor)
        for step_index in range(len(trajectory["runtime"]["steps"])):
            prefix = runtime_prefix(trajectory, step_index)
            prefix_rows = extractor.extract_runtime_steps(prefix)
            checked += 1
            if prefix_rows[step_index] != full[step_index]["stream_b"]:
                mismatches += 1
    return {"checked_states": checked, "mismatches": mismatches, "passed": mismatches == 0}


def select_examples(
    feature_rows: list[dict[str, Any]],
    labels_by_condition: dict[str, dict[str, dict[str, Any]]],
    records_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    by_traj: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in feature_rows:
        by_traj[(row["condition"], row["question_id"])].append(row)
    for key in by_traj:
        by_traj[key].sort(key=lambda item: item["step"])

    examples = []

    def label_at(condition: str, qid: str, step: int) -> dict[str, Any]:
        labels = labels_by_condition[condition][qid]["step_labels"]
        return labels[step]

    # 1. Successful retrieval with new evidence acquisition.
    for (condition, qid), rows in by_traj.items():
        if condition != "normal":
            continue
        labels = labels_by_condition[condition][qid]["step_labels"]
        if labels[0]["evidence_sufficient"]:
            continue
        later = next((lab for lab in labels if lab["evidence_sufficient"]), None)
        if later and rows[later["step"]]["stream_b"]["entity_new_count"] >= 0:
            examples.append(_example("successful_new_evidence", condition, qid, rows, labels, records_by_id[qid]))
            break

    # 2. Retrieval stagnation with insufficient evidence.
    stagnant = None
    for (condition, qid), rows in by_traj.items():
        labels = labels_by_condition[condition][qid]["step_labels"]
        if labels[-1]["evidence_sufficient"]:
            continue
        coverages = [lab["coverage_ratio"] for lab in labels]
        if coverages[-1] == coverages[max(0, len(coverages) - 3)]:
            candidate = _example("stagnation_insufficient", condition, qid, rows, labels, records_by_id[qid])
            if stagnant is None or rows[-1]["stream_b"]["lexical_novelty_mean"] < stagnant[0]:
                stagnant = (rows[-1]["stream_b"]["lexical_novelty_mean"], candidate)
    if stagnant:
        examples.append(stagnant[1])

    # 3. Retrieval saturation after sufficient evidence.
    used_ids = {item["question_id"] for item in examples}
    for (condition, qid), rows in by_traj.items():
        if qid in used_ids:
            continue
        labels = labels_by_condition[condition][qid]["step_labels"]
        first = labels_by_condition[condition][qid].get("first_sufficient_step")
        if first is None or first >= len(rows) - 1:
            continue
        after = rows[-1]["stream_b"]
        if after["lexical_novelty_mean"] <= rows[first]["stream_b"]["lexical_novelty_mean"]:
            examples.append(_example("saturation_after_sufficient", condition, qid, rows, labels, records_by_id[qid]))
            break

    # 4. Delayed evidence under ranking degradation.
    for (condition, qid), rows in by_traj.items():
        if condition != "ranking_degraded":
            continue
        normal_labels = labels_by_condition["normal"].get(qid)
        degraded_labels = labels_by_condition[condition][qid]
        if not normal_labels or degraded_labels.get("first_sufficient_step") is None:
            continue
        if normal_labels.get("first_sufficient_step") is None:
            continue
        if degraded_labels["first_sufficient_step"] > normal_labels["first_sufficient_step"]:
            examples.append(
                _example(
                    "delayed_evidence_ranking_degraded",
                    condition,
                    qid,
                    rows,
                    degraded_labels["step_labels"],
                    records_by_id[qid],
                )
            )
            break

    # 5. High JEV scores on incomplete evidence.
    for (condition, qid), rows in by_traj.items():
        labels = labels_by_condition[condition][qid]["step_labels"]
        for row, lab in zip(rows, labels):
            if (not lab["evidence_sufficient"]) and row.get("jev_score", 0) >= 0.70:
                examples.append(_example("high_jev_incomplete_evidence", condition, qid, rows, labels, records_by_id[qid]))
                break
        if examples and examples[-1]["pattern"] == "high_jev_incomplete_evidence":
            break

    # 6. Comparison questions requiring evidence about multiple entities.
    for (condition, qid), rows in by_traj.items():
        if records_by_id[qid].get("type") != "comparison":
            continue
        labels = labels_by_condition[condition][qid]["step_labels"]
        examples.append(_example("comparison_multiple_entities", condition, qid, rows, labels, records_by_id[qid]))
        break

    return examples


def _example(pattern, condition, qid, rows, labels, record) -> dict[str, Any]:
    timeline = []
    for row, lab in zip(rows, labels):
        timeline.append(
            {
                "step": row["step"],
                "jev_score": row.get("jev_score"),
                "entity_new_count": row["stream_b"]["entity_new_count"],
                "question_entity_coverage": row["stream_b"]["question_entity_coverage"],
                "lexical_novelty_mean": row["stream_b"]["lexical_novelty_mean"],
                "question_keyword_coverage": row["stream_b"]["question_keyword_coverage"],
                "entity_new_bridge_count": row["stream_b"]["entity_new_bridge_count"],
                "bm25_mean": row["stream_b"]["bm25_mean"],
                "offline_sufficient": lab["evidence_sufficient"],
                "offline_coverage_ratio": lab["coverage_ratio"],
            }
        )
    return {
        "pattern": pattern,
        "question_id": qid,
        "condition": condition,
        "question": record["question"],
        "offline_question_type": record.get("type"),
        "timeline": timeline,
    }


def main() -> None:
    cfg = load_feature_config()
    train_path = ROOT / cfg["data"]["train_json"]
    assert_not_validation_or_sealed(train_path)
    train_records = load_gold_json(train_path)
    selected = select_pilot_records(
        train_records,
        n_bridge=int(cfg["pilot"]["n_bridge"]),
        n_comparison=int(cfg["pilot"]["n_comparison"]),
    )
    if len(selected) != int(cfg["pilot"]["n_questions"]):
        raise RuntimeError("Pilot sample size does not match the configuration.")
    question_ids = [record["_id"] for record in selected]
    id_set = set(question_ids)
    records_by_id = {record["_id"]: record for record in selected}

    out = output_root(cfg) / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "sample_question_ids.json",
        {
            "split": "train",
            "n_questions": len(question_ids),
            "n_bridge": sum(1 for record in selected if record.get("type") == "bridge"),
            "n_comparison": sum(1 for record in selected if record.get("type") == "comparison"),
            "question_ids": question_ids,
            "selection": "first 30 bridge and first 20 comparison questions in training-file order",
        },
    )

    cache = LinguisticCache(cfg["spacy"]["model"])
    extractor = StreamBFeatureExtractor(cfg, cache=cache)
    rss_before = rss_mb()
    feature_rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    labels_by_condition: dict[str, dict[str, dict[str, Any]]] = {}
    started = time.perf_counter()
    annotation_started = time.perf_counter()
    # Warm the question annotations once so later timings separate spaCy reuse.
    for record in selected:
        cache.annotate(record["question"])
    annotation_warmup_s = time.perf_counter() - annotation_started

    for condition in CONDITIONS:
        assert_training_only("train")
        trajectories = load_train_trajectories(cfg, condition, id_set)
        scores = load_train_scores(cfg, condition, id_set)
        labels_by_condition[condition] = load_train_labels(cfg, condition, id_set)
        trajectories.sort(key=lambda row: question_ids.index(row["question_id"]))
        for trajectory in trajectories:
            history = VerifierHistoryExtractor(int(cfg["progress"]["rolling_window"]))
            extracted = []
            runtime_steps = trajectory["runtime"]["steps"]
            extractor.reset(trajectory["runtime"]["question"])
            for step in runtime_steps:
                t0 = time.perf_counter()
                new_texts = list(step.get("retrieved_document_texts") or [])
                accumulated = [item.get("text") or "" for item in (step.get("accumulated_sentences") or [])]
                stream_b = extractor.update(
                    step=int(step["step"]),
                    query=step.get("query") or "",
                    new_texts=new_texts,
                    new_sentence_ids=list(step.get("newly_added_sentence_ids") or []),
                    bm25_scores=original_bm25_scores(step),
                    accumulated_texts=accumulated,
                )
                score = scores.get((trajectory["question_id"], int(step["step"])))
                verifier = history.update(int(step["step"]), score)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(latency_ms)
                extracted.append((step, stream_b, verifier, score, latency_ms))
            for step, stream_b, verifier, score, latency_ms in extracted:
                feature_rows.append(
                    {
                        "question_id": trajectory["question_id"],
                        "split": "train",
                        "condition": condition,
                        "step": int(step["step"]),
                        "stream_b": stream_b,
                        "step_index": {"retrieval_step": float(step["step"])},
                        "verifier_history": verifier,
                        "jev_score": score,
                        "latency_ms": latency_ms,
                    }
                )

    total_runtime_s = time.perf_counter() - started
    rss_after = rss_mb()

    features_path = out / "features.jsonl"
    with features_path.open("w", encoding="utf-8") as handle:
        for row in feature_rows:
            public = {
                "question_id": row["question_id"],
                "split": row["split"],
                "condition": row["condition"],
                "step": row["step"],
                "stream_b": row["stream_b"],
                "step_index": row["step_index"],
                "verifier_history": row["verifier_history"],
            }
            handle.write(json.dumps(public, ensure_ascii=False) + "\n")

    # Determinism: recompute the first trajectory of each condition.
    determinism_mismatches = 0
    determinism_checked = 0
    for condition in CONDITIONS:
        trajectories = load_train_trajectories(cfg, condition, id_set)
        trajectory = sorted(trajectories, key=lambda row: row["question_id"])[0]
        first = extract_trajectory_features(trajectory, StreamBFeatureExtractor(cfg, cache=LinguisticCache()))
        second = extract_trajectory_features(trajectory, StreamBFeatureExtractor(cfg, cache=LinguisticCache()))
        for left, right in zip(first, second):
            determinism_checked += 1
            if left["stream_b"] != right["stream_b"]:
                determinism_mismatches += 1

    sample_trajectories = load_train_trajectories(cfg, "normal", id_set)
    prefix_check = prefix_consistency_sample(sample_trajectories, StreamBFeatureExtractor(cfg, cache=LinguisticCache()))

    # spaCy overhead on unique pilot sentences.
    unique_texts = []
    seen_texts = set()
    for condition in CONDITIONS:
        for trajectory in load_train_trajectories(cfg, condition, id_set):
            for step in trajectory["runtime"]["steps"]:
                for text in step.get("retrieved_document_texts") or []:
                    if text not in seen_texts:
                        seen_texts.add(text)
                        unique_texts.append(text)
    overhead_cache = LinguisticCache(cfg["spacy"]["model"])
    t_spacy = time.perf_counter()
    for text in unique_texts:
        overhead_cache.annotate(text)
    spacy_unique_s = time.perf_counter() - t_spacy

    stats = feature_stats(feature_rows)
    first_step_errors = check_first_step(feature_rows)
    invalid = {
        "stream_b": invalid_counts(feature_rows, "stream_b", STREAM_B_FEATURE_NAMES),
        "verifier_history": invalid_counts(feature_rows, "verifier_history", VERIFIER_HISTORY_FEATURE_NAMES),
    }
    examples = select_examples(feature_rows, labels_by_condition, records_by_id)
    missing_scores = sum(1 for row in feature_rows if row.get("jev_score") is None)

    n_states = len(feature_rows)
    mean_latency = mean(latencies_ms) or 0.0
    estimated_full_s = (mean_latency / 1000.0) * 23376
    bytes_per_state = features_path.stat().st_size / max(1, n_states)

    analysis = {
        "feature_config_id": cfg["feature_config_id"],
        "feature_config_sha256": cfg["_config_sha256"],
        "spacy_model": cfg["spacy"]["model"],
        "spacy_model_version": spacy_model_version(cfg["spacy"]["model"]),
        "n_questions": len(question_ids),
        "n_bridge": sum(1 for record in selected if record.get("type") == "bridge"),
        "n_comparison": sum(1 for record in selected if record.get("type") == "comparison"),
        "n_states": n_states,
        "n_stream_b_features": len(STREAM_B_FEATURE_NAMES),
        "n_verifier_history_features": len(VERIFIER_HISTORY_FEATURE_NAMES),
        "n_step_index_features": 1,
        "invalid_values": invalid,
        "missing_cached_jev_scores": missing_scores,
        "first_step_errors": first_step_errors,
        "determinism": {
            "checked_states": determinism_checked,
            "mismatches": determinism_mismatches,
            "passed": determinism_mismatches == 0,
        },
        "prefix_consistency": prefix_check,
        "latency_ms": {
            "mean": mean_latency,
            "median": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "max": max(latencies_ms) if latencies_ms else None,
        },
        "runtime": {
            "pilot_runtime_s": total_runtime_s,
            "annotation_warmup_s": annotation_warmup_s,
            "spacy_unique_sentence_s": spacy_unique_s,
            "n_unique_pilot_sentences": len(unique_texts),
            "spacy_calls_during_extraction": cache.n_spacy_calls,
            "rss_mb_before": rss_before,
            "rss_mb_after": rss_after,
            "estimated_full_development_runtime_s": estimated_full_s,
            "estimated_full_development_states": 23376,
            "feature_file_bytes": features_path.stat().st_size,
            "bytes_per_state": bytes_per_state,
            "estimated_full_feature_storage_bytes": bytes_per_state * 23376,
        },
        "feature_stats": stats,
        "examples": examples,
        "constant_features": [row["feature"] for row in stats if row["constant"]],
        "validation_questions_used": 0,
        "sealed_fresh_test_loaded": False,
        "controller_trained": False,
    }
    write_json(out / "pilot_analysis.json", analysis)
    write_json(
        out / "pilot_manifest.json",
        {
            "feature_config_id": cfg["feature_config_id"],
            "feature_config_sha256": cfg["_config_sha256"],
            "spacy_model": cfg["spacy"]["model"],
            "spacy_model_version": analysis["spacy_model_version"],
            "n_questions": len(question_ids),
            "n_states": n_states,
            "features_path": str(features_path.relative_to(ROOT)),
            "conditions": list(CONDITIONS),
            "split": "train",
        },
    )
    print(json.dumps({k: analysis[k] for k in ("n_questions", "n_states", "latency_ms", "invalid_values", "determinism", "prefix_consistency")}, indent=2))


if __name__ == "__main__":
    main()
