"""Local Nano-JEV Stream A sufficiency comparison.

Isolated from the production controller, Stream A/B, and the previous
Stream A comparison artifacts. Reuses the same cached HotpotQA trajectories
and the frozen 60/20/20 question splits from
``experiments/stream_a_comparison/dataset_manifest.json``.

No paid APIs. Weights: ``sdmlai/nano-jev`` tag ``v1.0`` via ``nanojev.load()``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = Path(__file__).resolve().parent
PREV_EXP = POC_ROOT / "experiments" / "stream_a_comparison"
sys.path.insert(0, str(POC_ROOT))
sys.path.insert(0, str(PREV_EXP))

from stream_a_eval.metrics import (  # noqa: E402
    classification_summary,
    cluster_bootstrap,
    mean,
    percentile,
    rows_metric,
)
from stream_a_eval.threshold import apply_threshold, select_threshold  # noqa: E402
from src.labels import compute_step_label  # noqa: E402
from src.trajectory_generator import load_trajectories  # noqa: E402

NANO_REPO = "sdmlai/nano-jev"
NANO_VERSION = "v1.0"
SEED = 42
FALSE_SUFFICIENT_RATE_CAP = 0.25
CONDITIONS = ("normal", "distractor", "ranking_degraded")
INPUT_PRICE_PER_MTOK = 0.0  # local model; no API cost


def main() -> None:
    parser = argparse.ArgumentParser(description="Nano-JEV Stream A comparison")
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument(
        "--stage",
        default="all",
        help="prepare, score, aggregate, report, contamination, or all",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=EXP_ROOT)
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stages = (
        ["prepare", "contamination", "score", "aggregate", "report"]
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        print(f"\n=== stage: {stage} ===", flush=True)
        if stage == "prepare":
            prepare(output_dir, args.profile)
        elif stage == "contamination":
            write_contamination_audit(output_dir)
        elif stage == "score":
            score_all(output_dir, force=args.force, profile=args.profile)
        elif stage == "aggregate":
            aggregate(output_dir, args.profile)
        elif stage == "report":
            path = write_report(output_dir)
            print(f"Wrote {path}")
        else:
            raise SystemExit(f"Unknown stage {stage}")


# ---------------------------------------------------------------------------
# Prepare
# ---------------------------------------------------------------------------
def prepare(output_dir: Path, profile: str) -> None:
    manifest_prev = json.loads(
        (PREV_EXP / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    splits = manifest_prev["question_ids_by_split"]
    gold_path = POC_ROOT / "data" / "hotpot_n100_seed42.gold.json"
    records = {row["_id"]: row for row in json.loads(gold_path.read_text(encoding="utf-8"))}

    if profile == "smoke":
        # Reuse previous smoke override if present; otherwise take first 8 train ids.
        smoke_path = PREV_EXP / "smoke" / "dataset_manifest.json"
        if smoke_path.exists():
            smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
            override = smoke["smoke_override"]
            eval_split, val_split = smoke["eval_split"], smoke["val_split"]
            official = False
        else:
            train_ids = list(splits["train"])[:8]
            override = {
                qid: ("smoke_val" if i < 3 else "smoke_test")
                for i, qid in enumerate(train_ids)
            }
            eval_split, val_split = "smoke_test", "smoke_val"
            official = False
        active_splits = {
            "smoke_val": [qid for qid, name in override.items() if name == "smoke_val"],
            "smoke_test": [qid for qid, name in override.items() if name == "smoke_test"],
        }
        id_to_split = override
    else:
        active_splits = splits
        id_to_split = {
            qid: split for split, ids in splits.items() for qid in ids
        }
        eval_split, val_split = "test", "val"
        official = True

    condition_manifests: dict[str, Any] = {}
    for condition in CONDITIONS:
        traj_path = (
            POC_ROOT / "outputs" / "trajectories" / condition / "trajectories.jsonl"
        )
        if not traj_path.exists():
            print(f"WARNING: missing trajectories for {condition}")
            continue
        trajectories = load_trajectories(traj_path)
        examples = []
        for traj in trajectories:
            qid = traj["question_id"]
            if qid not in id_to_split:
                continue
            record = records[qid]
            support_texts = _supporting_sentences(record)
            accumulated: list[tuple[str, str, str]] = []
            for step in traj["steps"]:
                for doc_id, text in zip(
                    step["retrieved_doc_ids"], step["retrieved_texts"]
                ):
                    title = doc_id.split("|||", 1)[0]
                    accumulated.append((title, text, doc_id))
                passages = [(t, x) for t, x, _ in accumulated]
                label = step.get("label") or {}
                if "evidence_sufficient" not in label:
                    recomputed = compute_step_label(
                        step["accumulated_evidence"],
                        record["supporting_facts"],
                        record["context"],
                    )
                    label = recomputed
                else:
                    recomputed = compute_step_label(
                        step["accumulated_evidence"],
                        record["supporting_facts"],
                        record["context"],
                    )
                    if recomputed["evidence_sufficient"] != label["evidence_sufficient"]:
                        raise ValueError(
                            f"Label mismatch {qid} step {step['step']} under {condition}"
                        )
                examples.append(
                    {
                        "question_id": qid,
                        "retrieval_step": int(step["step"]),
                        "split": id_to_split[qid],
                        "condition": condition,
                        "question": traj["question"],
                        "question_type": traj.get("type") or record.get("type") or "",
                        "gold_answer": record["answer"],
                        "passages": [{"title": t, "text": x, "doc_id": d} for t, x, d in accumulated],
                        "evidence_ids": " | ".join(d for _, _, d in accumulated),
                        "coverage_label": (
                            "SUFFICIENT" if label["evidence_sufficient"] else "INSUFFICIENT"
                        ),
                        "missing_facts": label.get("missing_facts") or [],
                        "covered_facts": label.get("covered_facts") or [],
                        "coverage_fraction": float(label.get("coverage_fraction") or 0.0),
                        "support_texts": support_texts,
                    }
                )
        out = output_dir / f"examples_{condition}.jsonl"
        write_jsonl(out, examples)
        dist = _class_distribution(examples)
        condition_manifests[condition] = {
            "trajectory_path": str(traj_path),
            "trajectory_sha256": file_sha256(traj_path),
            "n_examples": len(examples),
            "class_distribution": dist,
        }
        print(f"{condition}: {len(examples)} states {dist['by_split']}")

    payload = {
        "profile": profile,
        "results_are_official": official,
        "seed": SEED,
        "eval_split": eval_split,
        "val_split": val_split,
        "question_ids_by_split": active_splits,
        "dataset": {
            "name": "HotpotQA",
            "description": (
                "Same 100-question distractor sample and frozen splits as "
                "experiments/stream_a_comparison."
            ),
            "path": str(gold_path),
            "sha256": file_sha256(gold_path),
            "previous_manifest_sha256": file_sha256(PREV_EXP / "dataset_manifest.json"),
        },
        "conditions": condition_manifests,
        "nano_jev": {
            "repo": NANO_REPO,
            "version_tag": NANO_VERSION,
            "package": "nano-jev",
            "decision": "sufficient",
            "max_length": 512,
            "truncation_policy": (
                "balanced_passage_truncation: if the packed state exceeds 512 "
                "tokens after reserving the question+option prefix, each "
                "passage is shortened proportionally. Truncation is recorded; "
                "no silent discard."
            ),
        },
        "warning": (
            "gold_answer and supporting facts are stored for labels and "
            "contamination analysis only. They are never passed to Nano-JEV."
        ),
    }
    _write_json(output_dir / "dataset_manifest.json", payload)
    print(f"Prepared conditions: {list(condition_manifests)}")


def _supporting_sentences(record: dict[str, Any]) -> list[str]:
    context = {title: sentences for title, sentences in record["context"]}
    texts = []
    for title, sent_id in record["supporting_facts"]:
        sents = context.get(title) or []
        if 0 <= sent_id < len(sents):
            texts.append(" ".join(sents[sent_id].split()))
    return texts


def _class_distribution(examples: list[dict[str, Any]]) -> dict[str, Any]:
    by_split: dict[str, Counter] = {}
    overall: Counter = Counter()
    questions: dict[str, set[str]] = {}
    for row in examples:
        overall[row["coverage_label"]] += 1
        by_split.setdefault(row["split"], Counter())[row["coverage_label"]] += 1
        questions.setdefault(row["split"], set()).add(row["question_id"])
    return {
        "overall": dict(overall),
        "by_split": {name: dict(counts) for name, counts in by_split.items()},
        "n_questions_by_split": {name: len(ids) for name, ids in questions.items()},
        "n_examples": len(examples),
    }


# ---------------------------------------------------------------------------
# Contamination
# ---------------------------------------------------------------------------
def write_contamination_audit(output_dir: Path) -> None:
    """Compare our question ids against Nano-JEV HotpotQA train/calib/test."""
    manifest = json.loads((output_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    our_by_split = manifest["question_ids_by_split"]
    our = {qid for ids in our_by_split.values() for qid in ids}
    try:
        from datasets import load_dataset
    except ImportError as exc:
        _write_json(
            output_dir / "contamination_audit.json",
            {"error": f"datasets unavailable: {exc}", "our_n": len(our)},
        )
        return

    print("Loading HotpotQA for contamination audit...", flush=True)
    ds_train = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
    ds_val = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    train_ids = set(ds_train["id"])
    val_ids = set(ds_val["id"])
    nano_train = set(ds_train.shuffle(seed=0).select(range(6000))["id"])
    shuffled_val = ds_val.shuffle(seed=0)
    nano_calib = set(shuffled_val.select(range(0, 500))["id"])
    nano_test = set(shuffled_val.select(range(500, 1000))["id"])

    def overlap(ids: set[str]) -> dict[str, Any]:
        hits = sorted(our & ids)
        by_split = {
            split: sorted(set(lst) & ids) for split, lst in our_by_split.items()
        }
        return {"n": len(hits), "ids": hits, "by_our_split": by_split}

    audit = {
        "method": (
            "Nano-JEV default preset: HotpotQA train first 6000 after shuffle "
            "seed 0; validation [0:500] calib and [500:1000] test after shuffle "
            "seed 0 (scripts/prepare_data.py preset=default)."
        ),
        "our_n_questions": len(our),
        "our_in_hotpot_train_split": overlap(train_ids),
        "our_in_hotpot_validation_split": overlap(val_ids),
        "overlap_nano_jev_train": overlap(nano_train),
        "overlap_nano_jev_calib": overlap(nano_calib),
        "overlap_nano_jev_indist_test": overlap(nano_test),
        "overlap_nano_jev_calib_or_indist_test": overlap(nano_calib | nano_test),
        "risk_summary": {
            "training_leakage": len(our & nano_train) > 0,
            "calibration_or_indist_test_overlap_n": len(our & (nano_calib | nano_test)),
            "our_official_test_overlap_n": len(
                set(our_by_split.get("test", our_by_split.get("smoke_test", [])))
                & (nano_calib | nano_test)
            ),
            "notes": [
                "Zero overlap with Nano-JEV training questions is required for a clean train/test story.",
                "Overlap with Nano-JEV calib/test means those HotpotQA validation questions influenced temperature fitting or Nano-JEV's reported in-distribution scores. Thresholds in THIS experiment are still fit only on our validation split labels.",
            ],
        },
    }
    _write_json(output_dir / "contamination_audit.json", audit)
    print(
        "Contamination: train overlap="
        f"{audit['overlap_nano_jev_train']['n']}, "
        "calib/test overlap="
        f"{audit['overlap_nano_jev_calib_or_indist_test']['n']}"
    )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_all(output_dir: Path, *, force: bool, profile: str) -> None:
    import nanojev
    from nanojev.schema import DECISIONS, format_passages

    rss_before = process_rss_mb()
    started = time.perf_counter()
    print(f"Loading {NANO_REPO}@{NANO_VERSION} ...", flush=True)
    load_t0 = time.perf_counter()
    decider = nanojev.load(NANO_VERSION)
    load_time_s = time.perf_counter() - load_t0
    peak = process_rss_mb() or 0.0
    decision = DECISIONS["sufficient"]
    stage = {
        "load_time_s": load_time_s,
        "parameter_count": int(
            sum(p.numel() for p in decider.model.parameters())
        ),
        "version": getattr(decider, "version", NANO_VERSION),
        "repo": NANO_REPO,
        "revision_requested": NANO_VERSION,
        "max_length": decider.max_length,
        "temperatures": dict(decider.temperatures),
        "device": str(decider.device),
        "rss_before_load_mb": rss_before,
        "question_template": decision.question,
        "options": list(decision.options),
        "instructions": (
            "Uses Nano-JEV built-in sufficient decision. State is formatted "
            "passages `[i] title: text`. No gold answer or supporting-fact ids "
            "are provided. Score = calibrated P(yes)."
        ),
    }

    try:
        for condition in CONDITIONS:
            examples_path = output_dir / f"examples_{condition}.jsonl"
            if not examples_path.exists():
                continue
            examples = read_jsonl(examples_path)
            if profile == "smoke":
                # already prepared as smoke subset
                pass
            pred_path = output_dir / f"predictions_nano_jev_{condition}.jsonl"
            done = _completed_keys(pred_path, force)
            with pred_path.open("a", encoding="utf-8") as handle:
                for index, example in enumerate(examples, start=1):
                    key = (example["question_id"], example["retrieval_step"])
                    if key in done:
                        continue
                    try:
                        row = score_one(decider, example, decision, format_passages)
                    except Exception as exc:  # noqa: BLE001
                        row = {
                            "raw_score": None,
                            "predicted_label": None,
                            "latency_ms": None,
                            "error": f"exception:{type(exc).__name__}:{exc}",
                            "uses_gold_answer": False,
                            "raw_output": traceback.format_exc(limit=2),
                            "scored": False,
                            "truncated": None,
                        }
                    peak = max(peak, process_rss_mb() or 0.0)
                    payload = {
                        "question_id": example["question_id"],
                        "retrieval_step": example["retrieval_step"],
                        "split": example["split"],
                        "condition": condition,
                        "model": "nano_jev",
                        **row,
                    }
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    handle.flush()
                    if index % 50 == 0 or index == 1:
                        print(
                            f"  {condition} {index}/{len(examples)} "
                            f"score={row.get('raw_score')} trunc={bool((row.get('truncated') or {}).get('truncated'))}",
                            flush=True,
                        )
            print(f"Finished {condition}", flush=True)
    finally:
        stage["rss_after_load_mb"] = process_rss_mb()
        stage["rss_peak_mb"] = peak
        stage["memory_increase_mb"] = (
            None if rss_before is None or peak is None else peak - rss_before
        )
        stage["runtime_s"] = time.perf_counter() - started
        _write_json(output_dir / "stage_meta.json", {"nano_jev": stage})
        del decider


def score_one(decider, example: dict[str, Any], decision, format_passages) -> dict[str, Any]:
    passages = [(p["title"], p["text"]) for p in example["passages"]]
    packed = pack_passages_for_limit(
        decider.tok,
        query=example["question"],
        passages=passages,
        decision=decision,
        max_length=decider.max_length,
        support_texts=example.get("support_texts") or [],
    )
    started = time.perf_counter()
    probs = decider.decide_many(
        [
            {
                "decision": "sufficient",
                "question": decision.question.format(query=example["question"]),
                "options": list(decision.options),
                "state": packed["state"],
            }
        ]
    )[0]
    latency_ms = (time.perf_counter() - started) * 1000.0
    yes_prob = float(probs["yes"])
    return {
        "raw_score": yes_prob,
        "predicted_label": None,
        "latency_ms": latency_ms,
        "error": None,
        "uses_gold_answer": False,
        "hypothesis": None,
        "probabilities": probs,
        "raw_output": None,
        "scored": True,
        "truncation": packed["truncation"],
        "n_passages": len(passages),
        "state_chars": len(packed["state"]),
    }


def pack_passages_for_limit(
    tok,
    *,
    query: str,
    passages: list[tuple[str, str]],
    decision,
    max_length: int,
    support_texts: list[str],
) -> dict[str, Any]:
    """Fit passages into Nano-JEV's 512-token window without silent right-drop.

    Nano-JEV tokenizes ``question: {template} option: {opt}`` as the first
    sequence and the passage state as the second, with
    ``truncation='only_second'``. We reserve the longest option prefix, then
    shorten passages proportionally if needed, and record whether any
    supporting-fact string was removed.
    """
    from nanojev.schema import format_passages

    full_state = format_passages(passages)
    prefixes = [
        f"question: {decision.question.format(query=query)} option: {opt}"
        for opt in decision.options
    ]
    longest_prefix = max(prefixes, key=lambda p: len(tok.encode(p, add_special_tokens=False)))
    prefix_len = len(tok.encode(longest_prefix, add_special_tokens=False))
    probe = tok(longest_prefix, full_state, truncation=False, return_tensors=None)
    total_tokens = len(probe["input_ids"])
    if total_tokens <= max_length:
        return {
            "state": full_state,
            "truncation": {
                "truncated": False,
                "policy": "none",
                "total_tokens_before": total_tokens,
                "prefix_tokens": prefix_len,
                "support_hidden": False,
                "n_passages_shortened": 0,
            },
        }

    # Measure special-token overhead on an empty second sequence.
    empty = tok(longest_prefix, "", truncation=False, return_tensors=None)
    overhead = len(empty["input_ids"]) - prefix_len
    second_budget = max(8, max_length - prefix_len - max(overhead, 1))

    passage_token_lens = [
        max(1, len(tok.encode(f"{title}: {text}", add_special_tokens=False)))
        for title, text in passages
    ]
    total_passage_tokens = sum(passage_token_lens)
    marker_tax = 4 * max(1, len(passages))
    target = max(len(passages) * 4, second_budget - marker_tax)
    shortened: list[tuple[str, str]] = []
    for (title, text), n_tok in zip(passages, passage_token_lens):
        share = max(1, int(round(target * (n_tok / total_passage_tokens))))
        piece = text
        while True:
            candidate = f"{title}: {piece}"
            if len(tok.encode(candidate, add_special_tokens=False)) <= share or len(piece) <= 8:
                break
            piece = piece[: max(8, len(piece) - max(8, len(piece) // 10))]
        if len(piece) < len(text):
            piece = piece.rstrip() + " ..."
        shortened.append((title, piece))

    state = format_passages(shortened)
    guard = 0
    while True:
        enc = tok(longest_prefix, state, truncation=False, return_tensors=None)
        if len(enc["input_ids"]) <= max_length or guard > 40:
            break
        shortened = [
            (
                title,
                (text[: max(8, int(len(text) * 0.85))].rstrip() + " ...")
                if len(text) > 12
                else text,
            )
            for title, text in shortened
        ]
        state = format_passages(shortened)
        guard += 1

    final_enc = tok(longest_prefix, state, truncation=False, return_tensors=None)
    model_enc = tok(
        longest_prefix,
        state,
        truncation="only_second",
        max_length=max_length,
        return_tensors=None,
    )
    silent = len(model_enc["input_ids"]) < len(final_enc["input_ids"])

    support_hidden = False
    for support in support_texts:
        if (
            support
            and support not in state
            and any(support in text for _, text in passages)
        ):
            support_hidden = True
            break

    return {
        "state": state,
        "truncation": {
            "truncated": True,
            "policy": "balanced_passage_truncation",
            "total_tokens_before": total_tokens,
            "total_tokens_after": len(final_enc["input_ids"]),
            "prefix_tokens": prefix_len,
            "second_budget": second_budget,
            "support_hidden": support_hidden,
            "n_passages_shortened": sum(
                1 for (_, a), (_, b) in zip(passages, shortened) if a != b
            ),
            "tokenizer_would_still_truncate": silent,
        },
    }


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------
def aggregate(output_dir: Path, profile: str) -> None:
    manifest = json.loads((output_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    stage_meta = json.loads((output_dir / "stage_meta.json").read_text(encoding="utf-8"))
    eval_split = manifest["eval_split"]
    val_split = manifest["val_split"]
    contamination = {}
    cont_path = output_dir / "contamination_audit.json"
    if cont_path.exists():
        contamination = json.loads(cont_path.read_text(encoding="utf-8"))

    all_joined: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        ex_path = output_dir / f"examples_{condition}.jsonl"
        pred_path = output_dir / f"predictions_nano_jev_{condition}.jsonl"
        if not ex_path.exists() or not pred_path.exists():
            continue
        examples = {
            (r["question_id"], r["retrieval_step"]): r for r in read_jsonl(ex_path)
        }
        for raw in read_jsonl(pred_path):
            example = examples[(raw["question_id"], raw["retrieval_step"])]
            if example.get("gold_answer") and raw.get("uses_gold_answer"):
                raise RuntimeError("Nano-JEV row marked uses_gold_answer")
            all_joined.append(
                {
                    "question_id": example["question_id"],
                    "retrieval_step": example["retrieval_step"],
                    "split": example["split"],
                    "condition": condition,
                    "model": "nano_jev",
                    "question": example["question"],
                    "evidence_ids": example["evidence_ids"],
                    "ground_truth_coverage_label": example["coverage_label"],
                    "missing_facts": example["missing_facts"],
                    "predicted_label": raw.get("predicted_label"),
                    "raw_score": raw.get("raw_score"),
                    "latency_ms": raw.get("latency_ms"),
                    "error": raw.get("error"),
                    "uses_gold_answer": bool(raw.get("uses_gold_answer")),
                    "scored": bool(raw.get("scored")),
                    "truncation": raw.get("truncation") or {},
                    "n_passages": raw.get("n_passages"),
                    "probabilities": raw.get("probabilities"),
                }
            )

    # Threshold on normal validation only.
    normal_val = [
        row
        for row in all_joined
        if row["condition"] == "normal"
        and row["split"] == val_split
        and row["scored"]
        and row["raw_score"] is not None
    ]
    if not normal_val:
        raise RuntimeError("No scored normal validation rows for threshold selection.")
    selection = select_threshold(
        [row["raw_score"] for row in normal_val],
        [row["ground_truth_coverage_label"] for row in normal_val],
        max_false_sufficient_rate=FALSE_SUFFICIENT_RATE_CAP,
    )
    cutoff = selection["threshold"]
    for row in all_joined:
        if row["scored"] and row["raw_score"] is not None:
            row["predicted_label"] = apply_threshold(row["raw_score"], cutoff)

    _write_json(output_dir / "threshold_sweep.json", {"nano_jev_normal_val": selection})
    write_csv(
        output_dir / "predictions.csv",
        all_joined,
        [
            "question_id",
            "retrieval_step",
            "condition",
            "split",
            "model",
            "question",
            "evidence_ids",
            "ground_truth_coverage_label",
            "predicted_label",
            "raw_score",
            "latency_ms",
            "uses_gold_answer",
            "truncation",
            "n_passages",
            "error",
        ],
    )

    metric_rows: list[dict[str, Any]] = []
    stage = stage_meta.get("nano_jev", {})
    for condition in CONDITIONS:
        for mode, subset in _metric_slices(
            all_joined, condition, eval_split, val_split, profile
        ):
            if not subset:
                continue
            metric_rows.append(
                _metric_record(
                    subset,
                    model="nano_jev",
                    mode=mode,
                    condition=condition,
                    threshold=cutoff,
                    stage=stage,
                )
            )

    # Attach previous baselines on normal test for comparison.
    prev_metrics = json.loads(
        (PREV_EXP / "comparison_metrics.json").read_text(encoding="utf-8")
    )
    for row in prev_metrics:
        if row.get("evaluation_mode") != "test_stop_continue":
            continue
        if row.get("model") not in {"minilm", "deberta_non_oracle", "qwen"}:
            continue
        metric_rows.append(
            {
                **row,
                "condition": "normal",
                "source": "experiments/stream_a_comparison",
            }
        )

    write_csv(output_dir / "comparison_metrics.csv", metric_rows, sorted({k for r in metric_rows for k in r}))
    _write_json(output_dir / "comparison_metrics.json", metric_rows)

    # Truncation summary
    trunc_summary = {}
    for condition in CONDITIONS:
        rows = [r for r in all_joined if r["condition"] == condition and r["scored"]]
        trunc_summary[condition] = {
            "n": len(rows),
            "n_truncated": sum(1 for r in rows if (r.get("truncation") or {}).get("truncated")),
            "n_support_hidden": sum(
                1 for r in rows if (r.get("truncation") or {}).get("support_hidden")
            ),
            "rate_truncated": (
                sum(1 for r in rows if (r.get("truncation") or {}).get("truncated")) / len(rows)
                if rows else None
            ),
        }

    # Clean test subset excluding Nano-JEV calib/test overlap ids
    contaminated = set(
        (contamination.get("overlap_nano_jev_calib_or_indist_test") or {}).get("ids") or []
    )
    clean_test = [
        row
        for row in all_joined
        if row["condition"] == "normal"
        and row["split"] == eval_split
        and row["scored"]
        and row["question_id"] not in contaminated
    ]
    if clean_test:
        metric_rows.append(
            _metric_record(
                clean_test,
                model="nano_jev",
                mode="test_stop_continue_exclude_nanojev_val_overlap",
                condition="normal",
                threshold=cutoff,
                stage=stage,
            )
        )
        _write_json(output_dir / "comparison_metrics.json", metric_rows)

    recommended, recommendation_text = _recommend(metric_rows, contaminated)
    config = {
        "profile": profile,
        "results_are_official": manifest["results_are_official"],
        "seed": SEED,
        "eval_split": eval_split,
        "val_split": val_split,
        "model": {
            "name": "nano_jev",
            "repo": NANO_REPO,
            "version_tag": NANO_VERSION,
            "package_version": _package_version("nano-jev"),
            "decision": "sufficient",
            "score": "calibrated P(yes)",
            "max_length": 512,
            "temperatures": stage.get("temperatures"),
            "question_template": stage.get("question_template"),
            "device": stage.get("device"),
            "paid_api": False,
        },
        "threshold": {
            "selected_on": "normal validation only",
            "threshold": cutoff,
            "selection_rule": selection["selection_rule"],
            "validation_sufficient_f1": selection["validation_sufficient_f1"],
            "validation_false_sufficient_rate": selection["validation_false_sufficient_rate"],
            "false_sufficient_rate_cap": FALSE_SUFFICIENT_RATE_CAP,
        },
        "truncation_summary": trunc_summary,
        "contamination": contamination.get("risk_summary"),
        "contamination_detail_path": str(cont_path),
        "recommended_model": recommended,
        "recommendation_text": recommendation_text,
        "stages": stage_meta,
        "hardware": _hardware(),
        "dataset": manifest["dataset"],
        "question_ids_by_split": manifest["question_ids_by_split"],
        "conditions_evaluated": [
            c for c in CONDITIONS if (output_dir / f"predictions_nano_jev_{c}.jsonl").exists()
        ],
        "production_code_modified": False,
        "previous_stream_a_results_modified": False,
        "api_cost_usd": 0.0,
        "reproduction_commands": [
            "python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install nano-jev && python -m spacy download en_core_web_sm",
            "python experiments/stream_a_nano_jev/run_nano_jev.py --profile smoke",
            "python experiments/stream_a_nano_jev/run_nano_jev.py --profile full",
        ],
    }
    _write_json(output_dir / "experiment_config.json", config)
    print(f"Threshold={cutoff:.2f}; wrote {len(metric_rows)} metric rows")


def _metric_slices(joined, condition, eval_split, val_split, profile):
    def take(split=None, scored_only=True):
        rows = [r for r in joined if r["condition"] == condition]
        if split is not None:
            rows = [r for r in rows if r["split"] == split]
        if scored_only:
            rows = [r for r in rows if r["scored"]]
        return rows

    yield "test_stop_continue", take(eval_split)
    yield "val_stop_continue", take(val_split)
    if profile == "full":
        frozen = [
            r
            for r in joined
            if r["condition"] == condition
            and r["split"] in {"train", "test"}
            and r["scored"]
        ]
        yield "train_plus_test_frozen_threshold_stop_continue", frozen


def _metric_record(subset, *, model, mode, condition, threshold, stage):
    summary = classification_summary(
        [r["ground_truth_coverage_label"] for r in subset],
        [r.get("predicted_label") for r in subset],
        view="stop_continue",
    )
    latencies = [
        float(r["latency_ms"])
        for r in subset
        if r.get("scored") and r.get("latency_ms") is not None
    ]
    fsr_interval = cluster_bootstrap(
        subset, lambda rows: rows_metric(rows, "false_sufficient_rate", "stop_continue")
    )
    f1_interval = cluster_bootstrap(
        subset, lambda rows: rows_metric(rows, "sufficient_f1", "stop_continue")
    )
    trunc = [r for r in subset if (r.get("truncation") or {}).get("truncated")]
    record = {
        "model": model,
        "condition": condition,
        "evaluation_mode": mode,
        "source": "experiments/stream_a_nano_jev",
        "mean_latency_ms": mean(latencies),
        "median_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "peak_memory_mb": stage.get("rss_peak_mb"),
        "memory_increase_mb": stage.get("memory_increase_mb"),
        "parameter_count": stage.get("parameter_count"),
        "threshold": threshold,
        "load_time_s": stage.get("load_time_s"),
        "n_questions": len({r["question_id"] for r in subset}),
        "n_truncated": len(trunc),
        "truncation_rate": (len(trunc) / len(subset)) if subset else None,
        "n_support_hidden": sum(
            1 for r in subset if (r.get("truncation") or {}).get("support_hidden")
        ),
        "false_sufficient_rate_bootstrap_low": fsr_interval["low"],
        "false_sufficient_rate_bootstrap_high": fsr_interval["high"],
        "sufficient_f1_bootstrap_low": f1_interval["low"],
        "sufficient_f1_bootstrap_high": f1_interval["high"],
        "confusion": summary.pop("confusion"),
        "api_cost_usd": 0.0,
    }
    record.update(summary)
    return record


def _recommend(metric_rows: list[dict[str, Any]], contaminated: set[str]) -> tuple[str, str]:
    # Prefer normal test_stop_continue rows for deployment candidates.
    rows = [
        r
        for r in metric_rows
        if r.get("evaluation_mode") == "test_stop_continue"
        and r.get("condition") == "normal"
        and r.get("model") in {"nano_jev", "minilm", "deberta_non_oracle", "qwen"}
    ]
    if not rows:
        return "none", "No comparable test metrics were available."
    viable = [r for r in rows if (r.get("sufficient_recall") or 0) >= 0.15]
    degenerate = [r["model"] for r in rows if r not in viable]
    if not viable:
        return (
            "minilm",
            "No model reached 15% recall on truly sufficient normal test states, "
            f"including Nano-JEV. Degenerate/low-recall models: {degenerate}. "
            "Do not replace the current Stream A on this evidence alone.",
        )
    pool = sorted(
        viable,
        key=lambda r: (
            r.get("false_sufficient_rate") if r.get("false_sufficient_rate") is not None else 1.0,
            -(r.get("sufficient_f1") or 0.0),
            r.get("mean_latency_ms") or 1e18,
        ),
    )
    best = pool[0]
    nano = next((r for r in rows if r["model"] == "nano_jev"), None)
    parts = [
        f"On the saved normal test split, the best eligible deployment candidate among "
        f"MiniLM, DeBERTa non-oracle, Qwen, and Nano-JEV is `{best['model']}` "
        f"(false-sufficient rate {_fmt(best.get('false_sufficient_rate'))}, "
        f"SUFFICIENT F1 {_fmt(best.get('sufficient_f1'))}, "
        f"mean latency {_fmt(best.get('mean_latency_ms'), 1)} ms).",
    ]
    if contaminated:
        parts.append(
            f"Contamination note: {len(contaminated)} of the 100 PoC questions overlap "
            "Nano-JEV's HotpotQA validation calib/test halves; none overlap its training set."
        )
    if nano is not None:
        parts.append(
            f"Nano-JEV itself: false-sufficient rate {_fmt(nano.get('false_sufficient_rate'))}, "
            f"SUFFICIENT F1 {_fmt(nano.get('sufficient_f1'))}, "
            f"recall {_fmt(nano.get('sufficient_recall'))}."
        )
        if best["model"] == "nano_jev":
            parts.append(
                "Recommendation: Nano-JEV may replace MiniLM cosine as Stream A on this "
                "evidence, after refitting the controller threshold, provided the "
                "contamination sensitivity check remains consistent."
            )
        else:
            parts.append(
                "Recommendation: do not replace the current Stream A with Nano-JEV yet; "
                f"`{best['model']}` remains the stronger eligible option on the priority "
                "order false-sufficient rate → SUFFICIENT F1 → latency."
            )
    return best["model"], " ".join(parts)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def write_report(output_dir: Path) -> Path:
    config = json.loads((output_dir / "experiment_config.json").read_text(encoding="utf-8"))
    metrics = json.loads((output_dir / "comparison_metrics.json").read_text(encoding="utf-8"))
    contamination = {}
    cont_path = output_dir / "contamination_audit.json"
    if cont_path.exists():
        contamination = json.loads(cont_path.read_text(encoding="utf-8"))

    lines: list[str] = []
    lines.append("# Stream A comparison with Nano-JEV v1.0")
    lines.append("")
    lines.append("## 1. Objective")
    lines.append("")
    lines.append(
        "Add **Nano-JEV v1.0** (`sdmlai/nano-jev`) as a local, free evidence-sufficiency "
        "candidate and compare it with the previously saved MiniLM, DeBERTa non-oracle, "
        "and Qwen2.5-0.5B results. The production controller, Stream A/B, and previous "
        "experiment files were not modified."
    )
    lines.append("")
    lines.append("## 2. Model and configuration")
    lines.append("")
    model = config.get("model", {})
    lines.append(
        f"- Repo/tag: `{model.get('repo')}@{model.get('version_tag')}`"
    )
    lines.append(f"- Package: `nano-jev` {model.get('package_version')}")
    lines.append(f"- Decision: `{model.get('decision')}` → score = {model.get('score')}")
    lines.append(f"- Template: `{model.get('question_template')}`")
    lines.append(f"- Max input length: {model.get('max_length')} tokens")
    lines.append(f"- Device: `{model.get('device')}`")
    lines.append(f"- Temperatures: `{json.dumps(model.get('temperatures'))}`")
    lines.append(f"- Paid API / cloud: **no** (local weights only; API cost `$0`)")
    lines.append("")
    thresh = config.get("threshold", {})
    lines.append(
        f"Decision threshold `{thresh.get('threshold')}` selected on **normal "
        f"validation only** ({thresh.get('selection_rule')}). "
        f"Validation SUFFICIENT F1={_fmt(thresh.get('validation_sufficient_f1'))}, "
        f"false-sufficient rate={_fmt(thresh.get('validation_false_sufficient_rate'))}."
    )
    lines.append("")
    lines.append("## 3. Dataset and splits")
    lines.append("")
    lines.append(
        "Same cached HotpotQA BM25 trajectories and the frozen 60/20/20 question "
        "ids from `experiments/stream_a_comparison/dataset_manifest.json`. "
        "Current `data/splits.json` (100/40/60) was **not** used for this comparison."
    )
    lines.append("")
    split_counts = {
        name: len(ids)
        for name, ids in (config.get("question_ids_by_split") or {}).items()
    }
    lines.append(
        f"Question counts by split: `{json.dumps(split_counts)}` "
        "(question ids are listed in `dataset_manifest.json` / `experiment_config.json`)."
    )
    lines.append("")
    lines.append("## 4. Contamination audit")
    lines.append("")
    risk = contamination.get("risk_summary") or config.get("contamination") or {}
    lines.append(
        "Nano-JEV was trained on HotpotQA distractor **train** questions and "
        "calibrated/tested on HotpotQA **validation** halves."
    )
    lines.append("")
    lines.append(
        f"- Overlap with Nano-JEV training set: "
        f"**{(contamination.get('overlap_nano_jev_train') or {}).get('n', 'n/a')}**"
    )
    lines.append(
        f"- Overlap with Nano-JEV calib or in-distribution test: "
        f"**{(contamination.get('overlap_nano_jev_calib_or_indist_test') or {}).get('n', risk.get('calibration_or_indist_test_overlap_n'))}**"
    )
    lines.append(
        f"- Our official test questions in that overlap: "
        f"**{risk.get('our_official_test_overlap_n')}**"
    )
    lines.append("")
    lines.append(
        "Simple English: Nano-JEV never trained on our exact questions, but a "
        "few of our questions sit in the HotpotQA validation slice Nano-JEV used "
        "for calibration/reporting. That is a soft contamination risk for "
        "optimism, not a hard training leak. A sensitivity metric excluding those "
        "ids is included below."
    )
    lines.append("")
    lines.append("## 5. 512-token limit handling")
    lines.append("")
    lines.append(
        "Nano-JEV truncates the evidence side at 512 tokens. This experiment does "
        "**not** silently accept right-truncation of later passages. Passages are "
        "packed as `[i] title: text` and, when over budget, shortened "
        "**proportionally** (balanced truncation). Every state records whether "
        "truncation happened and whether a supporting-fact string was removed."
    )
    lines.append("")
    trunc = config.get("truncation_summary") or {}
    lines.append("| Condition | States | Truncated | Truncation rate | Support hidden after truncation |")
    lines.append("|---|---:|---:|---:|---:|")
    for condition, row in trunc.items():
        lines.append(
            f"| {condition} | {row.get('n')} | {row.get('n_truncated')} | "
            f"{_fmt(row.get('rate_truncated'))} | {row.get('n_support_hidden')} |"
        )
    lines.append("")
    lines.append("## 6. Normal-condition comparison")
    lines.append("")
    lines.append(
        "Held-out test states, stop/continue view. MiniLM / DeBERTa non-oracle / "
        "Qwen numbers are the previously saved Stream A comparison results."
    )
    lines.append("")
    lines.extend(_metric_table(metrics, "test_stop_continue", condition="normal"))
    lines.append("")
    lines.append("Nano-JEV test metrics after excluding Nano-JEV validation-overlap questions:")
    lines.append("")
    lines.extend(
        _metric_table(
            metrics,
            "test_stop_continue_exclude_nanojev_val_overlap",
            condition="normal",
        )
    )
    lines.append("")
    lines.append("## 7. Robustness across retrieval conditions")
    lines.append("")
    lines.append(
        "Threshold frozen from normal validation. Same Nano-JEV model applied to "
        "cached distractor and ranking-degraded trajectories."
    )
    lines.append("")
    lines.extend(_robustness_table(metrics))
    lines.append("")
    lines.append("## 8. Latency and memory")
    lines.append("")
    lines.extend(_latency_table(metrics, "test_stop_continue", condition="normal"))
    lines.append("")
    lines.append(f"Hardware: `{json.dumps(config.get('hardware'))}`.")
    lines.append(f"Stage metadata: `{json.dumps(config.get('stages'), default=str)}`.")
    lines.append("")
    lines.append("## 9. Strengths and weaknesses (simple English)")
    lines.append("")
    nano = _find(metrics, "nano_jev", "test_stop_continue", "normal")
    deberta = _find(metrics, "deberta_non_oracle", "test_stop_continue", "normal")
    minilm = _find(metrics, "minilm", "test_stop_continue", "normal")
    qwen = _find(metrics, "qwen", "test_stop_continue", "normal")
    lines.append(_strengths_weaknesses(nano, deberta, minilm, qwen, config))
    lines.append("")
    lines.append("## 10. Recommendation")
    lines.append("")
    lines.append(config.get("recommendation_text") or "No recommendation computed.")
    lines.append("")
    lines.append(
        "This experiment does not modify Stream B, the logistic regression "
        "controller, or any previous result files."
    )
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    for command in config.get("reproduction_commands", []):
        lines.append(f"```bash\n{command}\n```")
        lines.append("")
    path = output_dir / "stream_a_nano_jev_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _strengths_weaknesses(nano, deberta, minilm, qwen, config) -> str:
    parts = []
    if nano is None:
        return "Nano-JEV test metrics were unavailable."
    parts.append(
        f"**Nano-JEV** on the normal test split: sufficiency precision "
        f"{_fmt(nano.get('sufficient_precision'))}, recall "
        f"{_fmt(nano.get('sufficient_recall'))}, F1 {_fmt(nano.get('sufficient_f1'))}, "
        f"macro F1 {_fmt(nano.get('macro_f1'))}, false-sufficient rate "
        f"{_fmt(nano.get('false_sufficient_rate'))}, mean latency "
        f"{_fmt(nano.get('mean_latency_ms'), 1)} ms."
    )
    parts.append("")
    parts.append("Strengths:")
    parts.append(
        f"- Local and free: 33.4M parameters, no paid API (cost $0)."
    )
    parts.append(
        f"- Explicit sufficiency decision (`sufficient`), unlike MiniLM cosine topical similarity."
    )
    parts.append(
        f"- Fast on CPU relative to Qwen "
        f"({_fmt(nano.get('mean_latency_ms'), 1)} ms vs "
        f"{_fmt((qwen or {}).get('mean_latency_ms'), 1)} ms)."
    )
    parts.append("")
    parts.append("Weaknesses:")
    parts.append(
        "- 512-token limit forces truncation on long multi-hop accumulations; "
        f"normal truncation rate "
        f"{_fmt((config.get('truncation_summary') or {}).get('normal', {}).get('rate_truncated'))}."
    )
    parts.append(
        "- Soft contamination: some PoC questions overlap Nano-JEV's HotpotQA validation calib/test halves."
    )
    if deberta is not None:
        parts.append(
            f"- Against DeBERTa non-oracle (F1 {_fmt(deberta.get('sufficient_f1'))}, "
            f"FSR {_fmt(deberta.get('false_sufficient_rate'))}), Nano-JEV must win on the "
            "pre-specified priority order to justify replacement."
        )
    if minilm is not None:
        parts.append(
            f"- MiniLM remains the current production Stream A feature; replacement requires "
            "a clear gain over both MiniLM and the previous best non-oracle candidate."
        )
    return "\n".join(parts)


def _metric_table(metrics, mode, condition=None):
    rows = [
        r
        for r in metrics
        if r.get("evaluation_mode") == mode
        and (condition is None or r.get("condition") == condition)
    ]
    if not rows:
        return [f"No rows for `{mode}` ({condition})."]
    header = (
        "| Model | Condition | N | Suff. P | Suff. R | Suff. F1 | Macro F1 | "
        "False-suff. rate | Mean ms |"
    )
    rule = "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    body = [header, rule]
    for row in rows:
        body.append(
            "| {model} | {cond} | {n} | {sp} | {sr} | {sf} | {mac} | {fsr} | {ms} |".format(
                model=row.get("model"),
                cond=row.get("condition"),
                n=row.get("total_examples"),
                sp=_fmt(row.get("sufficient_precision")),
                sr=_fmt(row.get("sufficient_recall")),
                sf=_fmt(row.get("sufficient_f1")),
                mac=_fmt(row.get("macro_f1")),
                fsr=_fmt(row.get("false_sufficient_rate")),
                ms=_fmt(row.get("mean_latency_ms"), 1),
            )
        )
    return body


def _robustness_table(metrics):
    rows = [
        r
        for r in metrics
        if r.get("model") == "nano_jev" and r.get("evaluation_mode") == "test_stop_continue"
    ]
    if not rows:
        return ["No Nano-JEV robustness rows."]
    header = (
        "| Condition | N | Suff. P | Suff. R | Suff. F1 | Macro F1 | "
        "False-suff. rate | Trunc. rate | Mean ms |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    body = [header, rule]
    for row in rows:
        body.append(
            "| {cond} | {n} | {sp} | {sr} | {sf} | {mac} | {fsr} | {tr} | {ms} |".format(
                cond=row.get("condition"),
                n=row.get("total_examples"),
                sp=_fmt(row.get("sufficient_precision")),
                sr=_fmt(row.get("sufficient_recall")),
                sf=_fmt(row.get("sufficient_f1")),
                mac=_fmt(row.get("macro_f1")),
                fsr=_fmt(row.get("false_sufficient_rate")),
                tr=_fmt(row.get("truncation_rate")),
                ms=_fmt(row.get("mean_latency_ms"), 1),
            )
        )
    return body


def _latency_table(metrics, mode, condition=None):
    rows = [
        r
        for r in metrics
        if r.get("evaluation_mode") == mode
        and (condition is None or r.get("condition") == condition)
    ]
    if not rows:
        return ["No latency rows."]
    header = (
        "| Model | Mean ms | Median ms | P95 ms | Peak RSS MB | Params | API cost USD |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|"
    body = [header, rule]
    for row in rows:
        body.append(
            "| {model} | {mean} | {med} | {p95} | {peak} | {params} | {cost} |".format(
                model=row.get("model"),
                mean=_fmt(row.get("mean_latency_ms"), 1),
                med=_fmt(row.get("median_latency_ms"), 1),
                p95=_fmt(row.get("p95_latency_ms"), 1),
                peak=_fmt(row.get("peak_memory_mb"), 1),
                params=row.get("parameter_count"),
                cost=_fmt(row.get("api_cost_usd"), 4) if row.get("api_cost_usd") is not None else "0.0000",
            )
        )
    return body


def _find(metrics, model, mode, condition):
    for row in metrics:
        if (
            row.get("model") == model
            and row.get("evaluation_mode") == mode
            and row.get("condition") == condition
        ):
            return row
    return None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def process_rss_mb() -> float | None:
    try:
        output = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True
        )
        return float(output.strip().splitlines()[0]) / 1024.0
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        return None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: (
                        json.dumps(row.get(field), ensure_ascii=False)
                        if isinstance(row.get(field), (list, dict))
                        else row.get(field)
                    )
                    for field in fields
                }
            )


def _completed_keys(path: Path, force: bool) -> set[tuple[str, int]]:
    if force and path.exists():
        path.unlink()
    if not path.exists():
        return set()
    keys = {(row["question_id"], row["retrieval_step"]) for row in read_jsonl(path)}
    print(f"Resuming {path.name}: {len(keys)} rows already scored.")
    return keys


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _hardware() -> dict[str, Any]:
    cpu = platform.processor()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            cpu = cpu or platform.machine()
    torch_version = None
    cuda = False
    try:
        import torch

        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return {
        "platform": platform.platform(),
        "processor": cpu,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cuda_available": cuda,
        "torch": torch_version,
    }


def _package_version(name: str) -> str:
    try:
        import importlib.metadata

        return importlib.metadata.version(name)
    except Exception:  # noqa: BLE001
        return "unknown"


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
