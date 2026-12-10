"""Full Stream A evaluation with Jev, stored apart from the MiniLM baseline.

Reads the preserved train trajectories and the saved MiniLM controller.
Writes only under outputs/jev_eval/. Does not modify outputs/trajectories,
outputs/models, outputs/metrics, or the baseline verifier cache.

Usage:
    set -a && source .env && set +a
    python scripts/run_jev_evaluation.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.baselines import FixedBudgetBaseline
from src.data_loader import filter_by_split, load_gold_json, load_splits
from src.evaluate import evaluate_controller
from src.robustness import sample_distractors
from src.semantic_verifier import (
    SemanticVerifier,
    is_jev_model,
    jev_evidence_sha256,
)
from src.stopping_controller import DualStreamController
from src.train import run_training
from src.trajectory_features import TrajectoryFeatureExtractor
from src.trajectory_generator import generate_and_save_trajectories, load_trajectories

ROOT = Path(__file__).parent.parent
OUT = ROOT / "outputs" / "jev_eval"
CONDITIONS = ("normal", "distractor", "ranking_degraded")
# Published Jev 1.14 input price. Output tokens are free.
# https://docs.typesafe.ai/models
INPUT_USD_PER_MILLION = 0.042
BASELINE_PATHS = [
    "config.yaml",
    "config_poc100.yaml",
    "data/splits.json",
    "outputs/models/controller_normal_logistic_regression.json",
    "outputs/models/training_meta_normal_logistic_regression.json",
    "outputs/metrics/summary.csv",
    "outputs/trajectories/normal/trajectories.jsonl",
    "outputs/trajectories/normal/trajectories_enriched.jsonl",
    "outputs/trajectories/distractor/trajectories.jsonl",
    "outputs/trajectories/distractor/trajectories_enriched.jsonl",
    "outputs/trajectories/ranking_degraded/trajectories.jsonl",
    "outputs/trajectories/ranking_degraded/trajectories_enriched.jsonl",
    "outputs/verifier_cache/normal/stream_a_cache.json",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def baseline_fingerprints() -> dict[str, str]:
    return {rel: file_sha256(ROOT / rel) for rel in BASELINE_PATHS}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_generation_module():
    path = ROOT / "scripts" / "generate_trajectories.py"
    spec = importlib.util.spec_from_file_location("generate_trajectories", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assert_splits(splits: dict[str, list[str]]) -> None:
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    if train & val or train & test or val & test:
        raise RuntimeError("Train, validation, and test question ids overlap.")
    if len(train) != 100 or len(val) != 40 or len(test) != 60:
        raise RuntimeError(
            f"Unexpected split sizes: {len(train)}/{len(val)}/{len(test)}."
        )


def assemble_trajectories(
    condition: str,
    records: list[dict[str, Any]],
    splits: dict[str, list[str]],
    cfg: dict[str, Any],
    generation,
) -> list[dict[str, Any]]:
    """Keep the preserved train trajectories and generate validation and test."""
    out_path = OUT / "trajectories" / condition / "trajectories.jsonl"
    preserved_path = ROOT / "outputs" / "trajectories" / condition / "trajectories.jsonl"
    preserved = load_trajectories(preserved_path)
    preserved_ids = {row["question_id"] for row in preserved}
    if preserved_ids != set(splits["train"]):
        raise RuntimeError(
            f"{condition} preserved trajectories are not exactly the train split."
        )

    if out_path.exists():
        assembled = load_trajectories(out_path)
        assembled_ids = {row["question_id"] for row in assembled}
        expected = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
        train_rows = {row["question_id"]: row for row in assembled if row["question_id"] in preserved_ids}
        unchanged = all(
            json.dumps(train_rows[row["question_id"]]["steps"], sort_keys=True)
            == json.dumps(row["steps"], sort_keys=True)
            for row in preserved
        )
        if assembled_ids == expected and unchanged and len(assembled) == len(expected):
            print(f"{condition}: using assembled trajectories at {out_path}")
            return assembled

    heldout_ids = set(splits["val"]) | set(splits["test"])
    heldout = [record for record in records if record["_id"] in heldout_ids]
    partial = OUT / "trajectories" / condition / "heldout_only.jsonl"
    retrieval = cfg["retrieval"]
    if condition == "ranking_degraded":
        generation._generate_ranking_degraded(
            heldout,
            partial,
            retrieval["top_k"],
            retrieval["max_loops"],
            retrieval["followup_strategy"],
            cfg["stream_b"]["spacy_model"],
            cfg["robustness"]["ranking_perturbation_prob"],
            cfg["robustness"]["ranking_perturbation_seed"],
            True,
        )
        generated = load_trajectories(partial)
    else:
        extra_fn = None
        if condition == "distractor":
            def extra_fn(record, pool=records):
                return sample_distractors(
                    record,
                    pool,
                    n_distractors=cfg["robustness"]["distractor_n"],
                    seed=cfg["robustness"]["distractor_seed"],
                )
        generated = generate_and_save_trajectories(
            heldout,
            output_path=partial,
            top_k=retrieval["top_k"],
            max_loops=retrieval["max_loops"],
            strategy=retrieval["followup_strategy"],
            spacy_model=cfg["stream_b"]["spacy_model"],
            extra_passages_fn=extra_fn,
            force=True,
        )

    generated_ids = {row["question_id"] for row in generated}
    if generated_ids != heldout_ids:
        raise RuntimeError(f"{condition} held-out generation missed question ids.")
    if generated_ids & preserved_ids:
        raise RuntimeError(f"{condition} held-out generation overlapped the train split.")

    assembled = preserved + generated
    write_jsonl(out_path, assembled)
    print(f"{condition}: wrote {len(assembled)} trajectories to {out_path}")
    return assembled


def needs_jev(question_id: str, condition: str, splits: dict[str, set[str]]) -> bool:
    """Score every normal question, and the test questions of the other conditions."""
    if condition == "normal":
        return True
    return question_id in splits["test"]


def enrich(
    trajectories: list[dict[str, Any]],
    verifier: SemanticVerifier,
    extractor: TrajectoryFeatureExtractor,
    question_ids: set[str],
    cache_every: int = 10,
) -> list[dict[str, Any]]:
    chosen = [traj for traj in trajectories if traj["question_id"] in question_ids]
    enriched = []
    for index, traj in enumerate(chosen, start=1):
        steps = traj["steps"]
        stream_b = extractor.extract(steps)
        new_steps = []
        for step, features in zip(steps, stream_b):
            score = verifier.score(
                question=traj["question"],
                accumulated_evidence=step["accumulated_evidence"],
                question_id=traj["question_id"],
                step=step["step"],
            )
            if verifier._mode == "jev":
                digest = jev_evidence_sha256(traj["question"], step["accumulated_evidence"])
                if score.get("evidence_sha256") != digest:
                    raise RuntimeError(
                        f"Jev evidence hash mismatch for {traj['question_id']} step {step['step']}."
                    )
                model = str(score.get("model", ""))
                if not is_jev_model(model) and not model.lower().startswith("jev"):
                    raise RuntimeError(f"Unexpected model id: {model}")
                if "nano" in model.lower():
                    raise RuntimeError(f"Refusing Nano-JEV model id: {model}")
            new_step = dict(step)
            new_step["stream_a"] = score
            new_step["stream_b"] = features
            new_steps.append(new_step)
        enriched.append(dict(traj, steps=new_steps))
        if index % cache_every == 0 or index == len(chosen):
            verifier.save_cache()
            print(f"  scored {index}/{len(chosen)}", flush=True)
    return enriched


def select_score_threshold(rows: list[dict[str, Any]]) -> tuple[float, float]:
    """Choose a raw-score cutoff on validation steps by STOP-class F1."""
    y_true = [1 if row["label"] else 0 for row in rows]
    best_t = 0.5
    best_f1 = -1.0
    for index in range(1, 20):
        threshold = index / 20
        y_pred = [1 if row["score"] >= threshold else 0 for row in rows]
        score = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = threshold
    return best_t, best_f1


def score_classification(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    y_true = [1 if row["label"] else 0 for row in rows]
    y_pred = [1 if row["score"] >= threshold else 0 for row in rows]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    false_pos = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 1)
    true_neg = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 0)
    return {
        "n_steps": len(rows),
        "threshold": threshold,
        "precision": round(float(precision[0]), 4),
        "recall": round(float(recall[0]), 4),
        "f1": round(float(f1[0]), 4),
        "false_sufficient_rate": round(false_pos / (false_pos + true_neg), 4) if (false_pos + true_neg) else None,
        "false_sufficient_n": false_pos,
        "insufficient_n": false_pos + true_neg,
    }


def add_false_sufficient(metrics: dict[str, Any], trajectories, test_ids, policy_fn) -> dict[str, Any]:
    y_true = []
    y_pred = []
    for traj in trajectories:
        if traj["question_id"] not in test_ids:
            continue
        stopping = policy_fn(traj["steps"])["stopping_step"]
        for step in traj["steps"]:
            y_true.append(1 if step.get("label", {}).get("evidence_sufficient", False) else 0)
            y_pred.append(1 if step["step"] >= stopping else 0)
    false_pos = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 1)
    true_neg = sum(1 for truth, pred in zip(y_true, y_pred) if truth == 0 and pred == 0)
    rate = false_pos / (false_pos + true_neg) if (false_pos + true_neg) else None
    metrics["step_classification"]["false_sufficient_rate"] = None if rate is None else round(rate, 4)
    metrics["step_classification"]["false_sufficient_n"] = false_pos
    metrics["step_classification"]["insufficient_n"] = false_pos + true_neg
    return metrics


def flat_scores(trajectories, question_ids) -> list[dict[str, Any]]:
    rows = []
    for traj in trajectories:
        if traj["question_id"] not in question_ids:
            continue
        for step in traj["steps"]:
            rows.append({
                "score": float(step["stream_a"]["score"]),
                "label": bool(step["label"]["evidence_sufficient"]),
            })
    return rows


def usage_summary(trajectories: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = []
    input_tokens = 0
    output_tokens = 0
    known_input = 0
    calls = 0
    models = set()
    for traj in trajectories:
        for step in traj["steps"]:
            score = step["stream_a"]
            calls += 1
            models.add(score.get("model"))
            if score.get("input_tokens") is not None:
                input_tokens += int(score["input_tokens"])
                known_input += 1
            if score.get("output_tokens") is not None:
                output_tokens += int(score["output_tokens"])
            latency = score.get("api_latency_s")
            if latency is None and not score.get("cache_hit"):
                latency = score.get("inference_time_s")
            if latency is not None:
                latencies.append(float(latency))
    cost = input_tokens / 1_000_000 * INPUT_USD_PER_MILLION
    return {
        "calls": calls,
        "models": sorted(model for model in models if model),
        "mean_api_latency_s": round(sum(latencies) / len(latencies), 4) if latencies else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "calls_with_token_counts": known_input,
        "input_usd_per_million": INPUT_USD_PER_MILLION,
        "estimated_input_cost_usd": round(cost, 6),
    }


def main() -> None:
    started = time.perf_counter()
    before = baseline_fingerprints()
    with (ROOT / "config.yaml").open() as handle:
        cfg = yaml.safe_load(handle)
    if not is_jev_model(cfg["stream_a"]["model"]):
        raise RuntimeError(f"config.yaml stream_a.model is not Jev: {cfg['stream_a']['model']}")

    splits = load_splits(ROOT / "data" / "splits.json")
    assert_splits(splits)
    split_sets = {name: set(ids) for name, ids in splits.items()}
    records = load_gold_json(ROOT / cfg["data"]["gold_json"])
    record_ids = {record["_id"] for record in records}
    missing = (split_sets["train"] | split_sets["val"] | split_sets["test"]) - record_ids
    if missing:
        raise RuntimeError(f"{len(missing)} split ids are missing from the gold file.")

    generation = load_generation_module()
    by_condition = {
        condition: assemble_trajectories(condition, records, splits, cfg, generation)
        for condition in CONDITIONS
    }

    extractor = TrajectoryFeatureExtractor(
        saturation_window=cfg["stream_b"]["saturation_window"],
        saturation_threshold=cfg["stream_b"]["saturation_threshold"],
        spacy_model=cfg["stream_b"]["spacy_model"],
    )
    jev = SemanticVerifier(
        model_name=cfg["stream_a"]["model"],
        cache_dir=OUT / "cache" / "jev",
    )
    if jev._mode != "jev":
        raise RuntimeError(f"Stream A did not load Jev. Mode is {jev._mode}.")

    jev_enriched = {}
    for condition, trajectories in by_condition.items():
        ids = {traj["question_id"] for traj in trajectories if needs_jev(traj["question_id"], condition, split_sets)}
        print(f"Jev scoring {condition}: {len(ids)} questions", flush=True)
        rows = enrich(trajectories, jev, extractor, ids)
        path = OUT / "enriched_jev" / f"{condition}.jsonl"
        write_jsonl(path, rows)
        jev_enriched[condition] = rows
    jev.save_cache()

    minilm = SemanticVerifier(
        model_name=SemanticVerifier.COSINE_MODEL,
        cache_dir=OUT / "cache" / "minilm",
    )
    if minilm._mode != "cosine_similarity_fallback":
        raise RuntimeError(f"MiniLM comparison did not load cosine mode. Mode is {minilm._mode}.")
    minilm_ids = {
        "normal": split_sets["train"] | split_sets["val"] | split_sets["test"],
        "distractor": split_sets["test"],
        "ranking_degraded": split_sets["test"],
    }
    minilm_enriched = {}
    for condition, trajectories in by_condition.items():
        print(f"MiniLM scoring {condition}: {len(minilm_ids[condition])} questions", flush=True)
        rows = enrich(trajectories, minilm, extractor, minilm_ids[condition])
        path = OUT / "enriched_minilm" / f"{condition}.jsonl"
        write_jsonl(path, rows)
        minilm_enriched[condition] = rows
    minilm.save_cache()

    print("Training the Jev controller on the normal train split.", flush=True)
    jev_controller = run_training(
        jev_enriched["normal"],
        train_ids=split_sets["train"],
        val_ids=split_sets["val"],
        model_type=cfg["classifier"]["model"],
        class_weight=cfg["classifier"]["class_weight"],
        max_iter=cfg["classifier"]["max_iter"],
        random_state=cfg["classifier"]["random_state"],
        output_dir=OUT / "models",
        condition="normal",
    )
    print("Training a MiniLM controller on the same splits for a matched comparison.", flush=True)
    matched_minilm = run_training(
        minilm_enriched["normal"],
        train_ids=split_sets["train"],
        val_ids=split_sets["val"],
        model_type=cfg["classifier"]["model"],
        class_weight=cfg["classifier"]["class_weight"],
        max_iter=cfg["classifier"]["max_iter"],
        random_state=cfg["classifier"]["random_state"],
        output_dir=OUT / "models_minilm_matched",
        condition="normal",
    )
    preserved = DualStreamController.load(
        ROOT / "outputs" / "models" / "controller_normal_logistic_regression.json"
    )
    fixed = FixedBudgetBaseline()

    jev_score_threshold, jev_val_f1 = select_score_threshold(
        flat_scores(jev_enriched["normal"], split_sets["val"])
    )
    minilm_score_threshold, minilm_val_f1 = select_score_threshold(
        flat_scores(minilm_enriched["normal"], split_sets["val"])
    )

    controllers = {
        "fixed_budget": fixed.predict,
        "minilm_preserved": preserved.predict_trajectory,
        "minilm_matched": matched_minilm.predict_trajectory,
        "jev": jev_controller.predict_trajectory,
    }
    comparison = []
    score_quality = []
    for condition in CONDITIONS:
        jev_rows = jev_enriched[condition]
        minilm_rows = minilm_enriched[condition]
        sources = {
            "fixed_budget": jev_rows,
            "minilm_preserved": minilm_rows,
            "minilm_matched": minilm_rows,
            "jev": jev_rows,
        }
        for name, policy in controllers.items():
            metrics = evaluate_controller(
                sources[name],
                split_sets["test"],
                policy_fn=policy,
                controller_name=name,
                output_dir=OUT / "metrics",
                condition=condition,
            )
            add_false_sufficient(metrics, sources[name], split_sets["test"], policy)
            agg = metrics["aggregate"]
            step = metrics["step_classification"]
            comparison.append({
                "controller": name,
                "condition": condition,
                "n_questions": agg["n_questions"],
                "precision": step["STOP"]["precision"],
                "recall": step["STOP"]["recall"],
                "f1": step["STOP"]["f1"],
                "false_sufficient_rate": step["false_sufficient_rate"],
                "avg_retrieval_loops": agg["avg_retrieval_loops"],
                "premature_stop_rate": agg["premature_stops"]["rate"],
                "avg_unnecessary_loops": agg["avg_unnecessary_loops"],
                "supporting_fact_coverage": agg["avg_coverage_at_stop"],
                "answer_accuracy": agg["answer_accuracy"],
            })
        for name, rows, threshold, val_f1 in (
            ("jev", jev_rows, jev_score_threshold, jev_val_f1),
            ("minilm", minilm_rows, minilm_score_threshold, minilm_val_f1),
        ):
            measured = score_classification(flat_scores(rows, split_sets["test"]), threshold)
            measured["model"] = name
            measured["condition"] = condition
            measured["validation_f1"] = round(val_f1, 4)
            score_quality.append(measured)

    after = baseline_fingerprints()
    if before != after:
        changed = [key for key in before if before[key] != after[key]]
        raise RuntimeError(f"Baseline files changed: {changed}")

    elapsed = time.perf_counter() - started
    summary = {
        "jev_requested_model": cfg["stream_a"]["model"],
        "jev_response_models": usage_summary(jev_enriched["normal"] + jev_enriched["distractor"] + jev_enriched["ranking_degraded"])["models"],
        "splits": {name: len(ids) for name, ids in splits.items()},
        "split_overlaps": 0,
        "jev_controller_threshold": jev_controller.threshold,
        "minilm_preserved_threshold": preserved.threshold,
        "minilm_matched_threshold": matched_minilm.threshold,
        "jev_score_threshold_from_validation": jev_score_threshold,
        "minilm_score_threshold_from_validation": minilm_score_threshold,
        "usage": usage_summary(
            jev_enriched["normal"] + jev_enriched["distractor"] + jev_enriched["ranking_degraded"]
        ),
        "end_to_end_s": round(elapsed, 1),
        "comparison": comparison,
        "score_quality": score_quality,
        "answer_accuracy": "not_measured — no answer generation stage implemented.",
        "baseline_files_unchanged": True,
    }
    write_json(OUT / "results.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
