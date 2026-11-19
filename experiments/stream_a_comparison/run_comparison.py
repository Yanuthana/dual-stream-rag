"""Run the isolated Stream A comparison.

The production stopping controller, Stream B, and cached baseline metrics are
not modified. MiniLM scoring goes through the existing cosine implementation
with the production cache turned off.

Examples
--------
Smoke test (10 training questions; does not touch the official test split):

    python experiments/stream_a_comparison/run_comparison.py --profile smoke

Official comparison (100 questions; thresholds from validation; metrics on test):

    python experiments/stream_a_comparison/run_comparison.py --profile full
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[2]
EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(POC_ROOT))
sys.path.insert(0, str(EXP_ROOT))

from stream_a_eval.adapters import (  # noqa: E402
    DebertaNLIScorer,
    MiniLMScorer,
    QwenSufficiencyScorer,
    local_deberta_snapshot,
    process_rss_mb,
    release_memory,
)
from stream_a_eval.analyze import error_rows  # noqa: E402
from stream_a_eval.constants import (  # noqa: E402
    DEBERTA_MODEL,
    EVIDENCE_CHAR_LIMIT,
    FALSE_SUFFICIENT_RATE_CAP,
    HIGH_SIMILARITY_SCORE,
    MAX_CANDIDATES,
    MINILM_MODEL,
    QWEN_MODEL,
    SEED,
)
from stream_a_eval.examples import (  # noqa: E402
    class_distribution,
    file_sha256,
    iter_examples,
    load_experiment_inputs,
    read_jsonl,
    smoke_split_override,
    write_jsonl,
)
from stream_a_eval.hypothesis import load_spacy  # noqa: E402
from stream_a_eval.metrics import (  # noqa: E402
    classification_summary,
    cluster_bootstrap,
    mean,
    percentile,
    rows_metric,
)
from stream_a_eval.report import recommendation_from_metrics, write_report  # noqa: E402
from stream_a_eval.threshold import apply_threshold, select_threshold  # noqa: E402

PREDICTION_EVAL_MODE = {
    "minilm": "minilm_cosine",
    "deberta_oracle": "deberta_oracle_nli",
    "deberta_non_oracle": "deberta_non_oracle_nli",
    "qwen": "qwen_categorical",
}

METRIC_FIELDS = [
    "model",
    "evaluation_mode",
    "total_examples",
    "sufficient_examples",
    "insufficient_examples",
    "sufficient_precision",
    "sufficient_recall",
    "sufficient_f1",
    "insufficient_precision",
    "insufficient_recall",
    "insufficient_f1",
    "macro_f1",
    "false_sufficient_rate",
    "false_sufficient_rate_bootstrap_low",
    "false_sufficient_rate_bootstrap_high",
    "sufficient_f1_bootstrap_low",
    "sufficient_f1_bootstrap_high",
    "mean_latency_ms",
    "median_latency_ms",
    "p95_latency_ms",
    "peak_memory_mb",
    "memory_increase_mb",
    "parameter_count",
    "invalid_output_rate",
    "unsupported_rate",
    "uncertain_rate",
    "threshold",
    "load_time_s",
    "n_questions",
    "n_excluded_unsupported",
]

PREDICTION_FIELDS = [
    "question_id",
    "retrieval_step",
    "model",
    "question",
    "evidence_ids",
    "ground_truth_coverage_label",
    "predicted_label",
    "raw_score",
    "inference_latency_ms",
    "evaluation_mode",
    "error",
    "uses_gold_answer",
    "hypothesis",
    "entailment",
    "contradiction",
    "neutral",
    "candidate_answer",
    "split",
    "truncation_hides_support",
    "raw_output",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream A model comparison")
    parser.add_argument("--profile", choices=("smoke", "full"), default="full")
    parser.add_argument(
        "--stage",
        default="all",
        help="prepare, minilm, deberta, qwen, aggregate, report, or all",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output_dir = args.output_dir or (
        EXP_ROOT / "smoke" if args.profile == "smoke" else EXP_ROOT
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    stages = (
        ["prepare", "minilm", "deberta", "qwen", "aggregate", "report"]
        if args.stage == "all"
        else [args.stage]
    )
    if "prepare" in stages or args.stage == "all":
        _touch_start(output_dir)
    for stage in stages:
        print(f"\n=== stage: {stage} ===", flush=True)
        if stage == "prepare":
            prepare(output_dir, args.profile)
        elif stage == "minilm":
            run_minilm(output_dir, force=args.force)
        elif stage == "deberta":
            run_deberta(output_dir, force=args.force)
        elif stage == "qwen":
            run_qwen(output_dir, force=args.force)
        elif stage == "aggregate":
            aggregate(output_dir, args.profile)
        elif stage == "report":
            path = write_report(output_dir)
            print(f"Wrote {path}")
        else:
            raise SystemExit(f"Unknown stage {stage}")


def prepare(output_dir: Path, profile: str) -> None:
    gold_path = POC_ROOT / "data" / "hotpot_n100_seed42.gold.json"
    splits_path = POC_ROOT / "data" / "splits.json"
    trajectory_path = POC_ROOT / "outputs" / "trajectories" / "normal" / "trajectories.jsonl"
    trajectories, records_by_id, splits = load_experiment_inputs(
        gold_path, splits_path, trajectory_path
    )
    if profile == "smoke":
        override = smoke_split_override(list(splits["train"]), seed=SEED)
        examples = iter_examples(
            trajectories,
            records_by_id,
            splits,
            question_ids=set(override),
            split_override=override,
        )
        eval_split, val_split = "smoke_test", "smoke_val"
        official = False
    else:
        examples = iter_examples(trajectories, records_by_id, splits)
        eval_split, val_split = "test", "val"
        official = True
        override = None

    _require_both_classes(examples, val_split, "threshold split")
    _require_both_classes(examples, eval_split, "evaluation split")
    distribution = class_distribution(examples)
    write_jsonl(output_dir / "examples.jsonl", [example.to_dict() for example in examples])
    manifest = {
        "warning": (
            "gold_answer is stored so the oracle-answer-conditioned NLI "
            "experiment can build a hypothesis. MiniLM and Qwen do not read it. "
            "Non-oracle NLI does not read it."
        ),
        "profile": profile,
        "results_are_official": official,
        "seed": SEED,
        "eval_split": eval_split,
        "val_split": val_split,
        "smoke_override": override,
        "class_distribution": distribution,
        "question_ids_by_split": _ids_by_split(examples),
        "dataset": {
            "name": "HotpotQA",
            "description": (
                "100-question distractor-sample from the HotpotQA development "
                "set, seed 42, file hotpot_n100_seed42.gold.json."
            ),
            "path": str(gold_path),
            "sha256": file_sha256(gold_path),
            "splits_path": str(splits_path),
            "splits_sha256": file_sha256(splits_path),
        },
        "retrieval": {
            "condition": "normal",
            "trajectory_path": str(trajectory_path),
            "trajectory_sha256": file_sha256(trajectory_path),
            "top_k": 3,
            "max_loops": 6,
            "followup_strategy": "entity_augmented",
            "rerun": False,
            "description": (
                "Closed-corpus BM25Okapi over each question's own sentence "
                "corpus. Top 3 unseen sentences per iteration. spaCy "
                "en_core_web_sm entity-augmented follow-up queries."
            ),
        },
    }
    _write_json(output_dir / "dataset_manifest.json", manifest)
    print(
        f"Prepared {len(examples)} evidence states "
        f"({distribution['n_questions_by_split']})."
    )
    print(f"Class distribution: {distribution['by_split']}")


def run_minilm(output_dir: Path, force: bool) -> None:
    examples = read_jsonl(output_dir / "examples.jsonl")
    path = output_dir / "predictions_minilm.jsonl"
    done = _completed_keys(path, force)
    rss_before = process_rss_mb()
    started = time.perf_counter()
    scorer = MiniLMScorer()
    peak = process_rss_mb() or 0.0
    try:
        with path.open("a", encoding="utf-8") as handle:
            for index, example in enumerate(examples, start=1):
                key = (example["question_id"], example["retrieval_step"])
                if key in done:
                    continue
                try:
                    scored = scorer.score_one(example["question"], example["evidence"])
                except Exception as exc:  # noqa: BLE001 — record and continue
                    scored = _exception_row(exc, uses_gold_answer=False)
                peak = max(peak, process_rss_mb() or 0.0)
                _append(handle, _base_row(example, "minilm", scored))
                if index % 25 == 0:
                    print(f"  minilm {index}/{len(examples)}", flush=True)
    finally:
        meta = _stage_meta(
            scorer,
            rss_before=rss_before,
            rss_peak=peak,
            runtime_s=time.perf_counter() - started,
            device=str(_safe_device()),
        )
        meta["scoring_mode"] = scorer.mode
        meta["revision"] = scorer.revision
        release_memory(scorer)
    _update_stage_meta(output_dir, "minilm", meta)
    print(f"MiniLM finished in {meta['runtime_s']:.1f}s, peak RSS {peak:.0f} MB")


def run_deberta(output_dir: Path, force: bool) -> None:
    examples = read_jsonl(output_dir / "examples.jsonl")
    oracle_path = output_dir / "predictions_deberta_oracle.jsonl"
    non_path = output_dir / "predictions_deberta_non_oracle.jsonl"
    oracle_done = _completed_keys(oracle_path, force)
    non_done = _completed_keys(non_path, force)
    rss_before = process_rss_mb()
    started = time.perf_counter()
    nlp = load_spacy()
    snapshot = local_deberta_snapshot(POC_ROOT)
    scorer = DebertaNLIScorer(snapshot, nlp)
    peak = process_rss_mb() or 0.0
    try:
        with oracle_path.open("a", encoding="utf-8") as oracle_handle, non_path.open(
            "a", encoding="utf-8"
        ) as non_handle:
            for index, example in enumerate(examples, start=1):
                key = (example["question_id"], example["retrieval_step"])
                if key not in oracle_done:
                    try:
                        scored = scorer.score_oracle(
                            example["question"],
                            example["evidence"],
                            example["gold_answer"],
                        )
                    except Exception as exc:  # noqa: BLE001
                        scored = _exception_row(exc, uses_gold_answer=True)
                    _append(oracle_handle, _base_row(example, "deberta_oracle", scored))
                if key not in non_done:
                    try:
                        scored = scorer.score_non_oracle(
                            example["question"],
                            example["evidence"],
                        )
                    except Exception as exc:  # noqa: BLE001
                        scored = _exception_row(exc, uses_gold_answer=False)
                    _append(non_handle, _base_row(example, "deberta_non_oracle", scored))
                peak = max(peak, process_rss_mb() or 0.0)
                if index % 10 == 0:
                    print(f"  deberta {index}/{len(examples)}", flush=True)
    finally:
        meta = _stage_meta(
            scorer,
            rss_before=rss_before,
            rss_peak=peak,
            runtime_s=time.perf_counter() - started,
            device=str(scorer.device),
        )
        meta["revision"] = scorer.revision
        meta["label2id"] = scorer.label2id
        meta["snapshot"] = str(snapshot) if snapshot else None
        release_memory(scorer)
    _update_stage_meta(output_dir, "deberta", meta)
    print(f"DeBERTa finished in {meta['runtime_s']:.1f}s, peak RSS {peak:.0f} MB")


def run_qwen(output_dir: Path, force: bool) -> None:
    examples = read_jsonl(output_dir / "examples.jsonl")
    path = output_dir / "predictions_qwen.jsonl"
    done = _completed_keys(path, force)
    rss_before = process_rss_mb()
    started = time.perf_counter()
    scorer = QwenSufficiencyScorer()
    peak = process_rss_mb() or 0.0
    try:
        with path.open("a", encoding="utf-8") as handle:
            for index, example in enumerate(examples, start=1):
                key = (example["question_id"], example["retrieval_step"])
                if key in done:
                    continue
                try:
                    scored = scorer.score_one(example["question"], example["evidence"])
                except Exception as exc:  # noqa: BLE001
                    scored = _exception_row(exc, uses_gold_answer=False)
                    scored["scored"] = True
                peak = max(peak, process_rss_mb() or 0.0)
                _append(handle, _base_row(example, "qwen", scored))
                if index % 5 == 0 or index == 1:
                    print(
                        f"  qwen {index}/{len(examples)} "
                        f"label={scored.get('predicted_label')} error={scored.get('error')}",
                        flush=True,
                    )
    finally:
        meta = _stage_meta(
            scorer,
            rss_before=rss_before,
            rss_peak=peak,
            runtime_s=time.perf_counter() - started,
            device=str(scorer.device),
        )
        meta["revision"] = scorer.revision
        release_memory(scorer)
    _update_stage_meta(output_dir, "qwen", meta)
    print(f"Qwen finished in {meta['runtime_s']:.1f}s, peak RSS {peak:.0f} MB")


def aggregate(output_dir: Path, profile: str) -> None:
    manifest = json.loads((output_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    examples = {
        (row["question_id"], row["retrieval_step"]): row
        for row in read_jsonl(output_dir / "examples.jsonl")
    }
    eval_split = manifest["eval_split"]
    val_split = manifest["val_split"]
    stage_meta = _read_stage_meta(output_dir)
    joined: list[dict[str, Any]] = []
    available_models: list[str] = []
    for model, filename in (
        ("minilm", "predictions_minilm.jsonl"),
        ("deberta_oracle", "predictions_deberta_oracle.jsonl"),
        ("deberta_non_oracle", "predictions_deberta_non_oracle.jsonl"),
        ("qwen", "predictions_qwen.jsonl"),
    ):
        path = output_dir / filename
        if not path.exists():
            print(f"Missing {filename}; that model will be omitted.")
            continue
        available_models.append(model)
        for raw in read_jsonl(path):
            example = examples[(raw["question_id"], raw["retrieval_step"])]
            joined.append(_join(example, raw))

    _assert_no_answer_leak(joined)
    val_ids = {row["question_id"] for row in joined if row["split"] == val_split}
    eval_ids = {row["question_id"] for row in joined if row["split"] == eval_split}
    if not val_ids.isdisjoint(eval_ids):
        raise RuntimeError("Validation and evaluation question ids overlap.")

    thresholds: dict[str, Any] = {}
    for model in available_models:
        if model == "qwen":
            thresholds[model] = {
                "threshold": None,
                "selection_rule": (
                    "Qwen emits categorical labels. No numeric threshold is fit. "
                    "UNCERTAIN and invalid outputs are not mapped to SUFFICIENT."
                ),
            }
            continue
        val_rows = [
            row for row in joined
            if row["model"] == model and row["split"] == val_split and row["scored"]
            and row["raw_score"] is not None
        ]
        if not val_rows:
            raise RuntimeError(f"No scored validation rows for {model}.")
        selection = select_threshold(
            [row["raw_score"] for row in val_rows],
            [row["ground_truth_coverage_label"] for row in val_rows],
        )
        thresholds[model] = selection
        cutoff = selection["threshold"]
        for row in joined:
            if row["model"] == model and row["scored"] and row["raw_score"] is not None:
                row["predicted_label"] = apply_threshold(row["raw_score"], cutoff)
        print(
            f"Threshold for {model}: {cutoff:.2f} "
            f"(val FSR={selection['validation_false_sufficient_rate']:.3f}, "
            f"val sufficient F1={selection['validation_sufficient_f1']:.3f})"
        )

    _write_json(
        output_dir / "threshold_sweep.json",
        {model: value for model, value in thresholds.items()},
    )
    write_csv(output_dir / "predictions.csv", joined, PREDICTION_FIELDS)

    metric_rows = _build_metric_rows(
        joined,
        thresholds,
        stage_meta,
        eval_split=eval_split,
        val_split=val_split,
        profile=profile,
    )
    write_csv(output_dir / "comparison_metrics.csv", metric_rows, METRIC_FIELDS)
    _write_json(output_dir / "comparison_metrics.json", metric_rows)

    eval_errors = error_rows(joined, eval_split=eval_split)
    write_csv(
        output_dir / "error_analysis.csv",
        eval_errors,
        [
            "question_id",
            "retrieval_step",
            "model",
            "category",
            "question",
            "evidence",
            "evidence_ids",
            "ground_truth_coverage_label",
            "predicted_label",
            "raw_score",
            "model_output",
            "missing_facts",
            "explanation",
        ],
    )
    error_counts: dict[str, int] = {}
    for row in eval_errors:
        error_counts[f"{row['model']}|{row['category']}"] = (
            error_counts.get(f"{row['model']}|{row['category']}", 0) + 1
        )
    samples = _error_samples(eval_errors)

    recommended, recommendation_text, integration_text = recommendation_from_metrics(metric_rows)
    if not manifest["results_are_official"]:
        recommendation_text = (
            "These figures are from the smoke test and are not the controlled "
            "comparison. " + recommendation_text
        )

    oracle_rows = [row for row in joined if row["model"] == "deberta_oracle"]
    unsupported_ids = sorted(
        {row["question_id"] for row in oracle_rows if not row["scored"]}
    )
    config = {
        "profile": profile,
        "results_are_official": manifest["results_are_official"],
        "seed": SEED,
        "eval_split": eval_split,
        "val_split": val_split,
        "n_test_questions": len(eval_ids),
        "n_val_questions": len(val_ids),
        "models": {
            "minilm": MINILM_MODEL,
            "deberta": DEBERTA_MODEL,
            "qwen": QWEN_MODEL,
        },
        "available_models": available_models,
        "recommended_model": recommended,
        "recommendation_text": recommendation_text,
        "integration_text": integration_text,
        "dataset": manifest["dataset"],
        "retrieval": manifest["retrieval"],
        "question_ids_by_split": manifest["question_ids_by_split"],
        "class_distribution": manifest["class_distribution"],
        "unsupported_oracle_question_ids": unsupported_ids,
        "evidence_char_limit": EVIDENCE_CHAR_LIMIT,
        "batch_size": 1,
        "max_candidates": MAX_CANDIDATES,
        "false_sufficient_rate_cap": FALSE_SUFFICIENT_RATE_CAP,
        "high_similarity_score": HIGH_SIMILARITY_SCORE,
        "threshold_selection": (
            "Validation split only. Maximise SUFFICIENT F1 subject to "
            f"false-sufficient rate <= {FALSE_SUFFICIENT_RATE_CAP}. "
            "Test labels are not an input to select_threshold."
        ),
        "thresholds": {
            model: {
                "threshold": value.get("threshold"),
                "selection_rule": value.get("selection_rule"),
                "validation_sufficient_f1": value.get("validation_sufficient_f1"),
                "validation_false_sufficient_rate": value.get("validation_false_sufficient_rate"),
            }
            for model, value in thresholds.items()
        },
        "stages": stage_meta,
        "hardware": _hardware(),
        "library_versions": _library_versions(),
        "minilm_production_cache_used": False,
        "stream_b_used": False,
        "logistic_regression_used": False,
        "production_code_modified": False,
        "error_category_counts": error_counts,
        "error_samples": samples,
        "total_runtime_s": _total_runtime(output_dir),
        "reproduction_commands": [
            "python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python -m spacy download en_core_web_sm",
            "python experiments/stream_a_comparison/run_comparison.py --profile smoke",
            "python experiments/stream_a_comparison/run_comparison.py --profile full",
            "python experiments/stream_a_comparison/tests/test_stream_a_eval.py",
        ],
    }
    _write_json(output_dir / "experiment_config.json", config)
    print(f"Wrote metrics for {len(metric_rows)} rows and {len(eval_errors)} error rows.")


def _build_metric_rows(
    joined: list[dict[str, Any]],
    thresholds: dict[str, Any],
    stage_meta: dict[str, Any],
    *,
    eval_split: str,
    val_split: str,
    profile: str,
) -> list[dict[str, Any]]:
    models = sorted({row["model"] for row in joined})
    rows: list[dict[str, Any]] = []
    slices: list[tuple[str, list[dict[str, Any]]]] = []

    def model_rows(model: str, split: str, scored_only: bool = True) -> list[dict[str, Any]]:
        selected = [
            row for row in joined if row["model"] == model and row["split"] == split
        ]
        if scored_only:
            selected = [row for row in selected if row["scored"]]
        return selected

    oracle_keys = {
        (row["question_id"], row["retrieval_step"])
        for row in joined
        if row["model"] == "deberta_oracle" and row["split"] == eval_split and row["scored"]
    }
    deployment_models = [model for model in ("minilm", "deberta_non_oracle", "qwen") if model in models]
    shared_keys = None
    for model in deployment_models:
        keys = {
            (row["question_id"], row["retrieval_step"])
            for row in model_rows(model, eval_split, scored_only=True)
        }
        shared_keys = keys if shared_keys is None else shared_keys & keys

    for model in models:
        slices.append(("test_stop_continue", model_rows(model, eval_split)))
        slices.append(("val_stop_continue", model_rows(model, val_split)))
        if model == "qwen":
            slices.append(("test_categorical", model_rows(model, eval_split)))
        if oracle_keys:
            slices.append((
                "test_oracle_subset_stop_continue",
                [
                    row for row in model_rows(model, eval_split)
                    if (row["question_id"], row["retrieval_step"]) in oracle_keys
                ],
            ))
        if shared_keys and model in deployment_models:
            slices.append((
                "test_shared_deployment_subset_stop_continue",
                [
                    row for row in model_rows(model, eval_split)
                    if (row["question_id"], row["retrieval_step"]) in shared_keys
                ],
            ))
        if profile == "full":
            frozen = [
                row for row in joined
                if row["model"] == model and row["split"] in {"train", "test"} and row["scored"]
            ]
            slices.append(("train_plus_test_frozen_threshold_stop_continue", frozen))

    seen: set[tuple[str, str]] = set()
    for mode, subset in slices:
        if not subset:
            continue
        model = subset[0]["model"]
        key = (model, mode)
        if key in seen:
            continue
        seen.add(key)
        view = "categorical" if mode == "test_categorical" else "stop_continue"
        all_in_split = [
            row for row in joined
            if row["model"] == model and row["split"] == subset[0]["split"]
        ]
        # train+test mixes splits; unsupported rate uses the same subset denominator.
        denominator = all_in_split if mode in {"test_stop_continue", "val_stop_continue", "test_categorical"} else subset
        rows.append(
            _metric_record(
                subset,
                model=model,
                mode=mode,
                view=view,
                threshold=thresholds.get(model, {}).get("threshold"),
                stage=_stage_for_model(stage_meta, model),
                unsupported_denominator=denominator,
            )
        )
    return rows


def _metric_record(
    subset: list[dict[str, Any]],
    *,
    model: str,
    mode: str,
    view: str,
    threshold: float | None,
    stage: dict[str, Any],
    unsupported_denominator: list[dict[str, Any]],
) -> dict[str, Any]:
    summary = classification_summary(
        [row["ground_truth_coverage_label"] for row in subset],
        [row.get("predicted_label") for row in subset],
        view=view,
    )
    latencies = [
        float(row["latency_ms"])
        for row in subset
        if row.get("scored") and row.get("latency_ms") is not None
    ]
    invalid = sum(
        1 for row in subset
        if row.get("scored") and row.get("predicted_label") in {None, ""}
    )
    unsupported = sum(1 for row in unsupported_denominator if not row.get("scored"))
    fsr_interval = cluster_bootstrap(
        subset,
        lambda rows: rows_metric(rows, "false_sufficient_rate", view),
    )
    f1_interval = cluster_bootstrap(
        subset,
        lambda rows: rows_metric(rows, "sufficient_f1", view),
    )
    record = {
        "model": model,
        "evaluation_mode": mode,
        "mean_latency_ms": mean(latencies),
        "median_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "peak_memory_mb": stage.get("rss_peak_mb"),
        "memory_increase_mb": stage.get("memory_increase_mb"),
        "parameter_count": stage.get("parameter_count"),
        "invalid_output_rate": (invalid / len(subset)) if subset else None,
        "unsupported_rate": (
            unsupported / len(unsupported_denominator) if unsupported_denominator else None
        ),
        "uncertain_rate": (
            summary["uncertain_count"] / summary["total_examples"]
            if summary["total_examples"] else None
        ),
        "threshold": threshold,
        "load_time_s": stage.get("load_time_s"),
        "n_questions": len({row["question_id"] for row in subset}),
        "n_excluded_unsupported": unsupported,
        "false_sufficient_rate_bootstrap_low": fsr_interval["low"],
        "false_sufficient_rate_bootstrap_high": fsr_interval["high"],
        "sufficient_f1_bootstrap_low": f1_interval["low"],
        "sufficient_f1_bootstrap_high": f1_interval["high"],
        "confusion": summary.pop("confusion"),
    }
    record.update(summary)
    return record


def _join(example: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    model = raw["model"]
    return {
        "question_id": example["question_id"],
        "retrieval_step": example["retrieval_step"],
        "split": example["split"],
        "model": model,
        "question": example["question"],
        "question_type": example["question_type"],
        "evidence": example["evidence"],
        "evidence_ids": example["evidence_ids"],
        "ground_truth_coverage_label": example["coverage_label"],
        "missing_facts": example["missing_facts"],
        "covered_facts": example["covered_facts"],
        "truncation_hides_support": example["truncation_hides_support"],
        "predicted_label": raw.get("predicted_label"),
        "raw_score": raw.get("raw_score"),
        "latency_ms": raw.get("latency_ms"),
        "inference_latency_ms": raw.get("latency_ms"),
        "evaluation_mode": PREDICTION_EVAL_MODE[model],
        "error": raw.get("error"),
        "uses_gold_answer": bool(raw.get("uses_gold_answer")),
        "hypothesis": raw.get("hypothesis"),
        "conversion_method": raw.get("conversion_method"),
        "entailment": raw.get("entailment"),
        "contradiction": raw.get("contradiction"),
        "neutral": raw.get("neutral"),
        "candidate_answer": raw.get("candidate_answer"),
        "raw_output": raw.get("raw_output"),
        "scored": bool(raw.get("scored")),
    }


def _assert_no_answer_leak(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row["model"] in {"minilm", "qwen", "deberta_non_oracle"} and row["uses_gold_answer"]:
            raise RuntimeError(
                f"{row['model']} marked uses_gold_answer on {row['question_id']}."
            )
        if row["model"] in {"minilm", "qwen"} and row.get("hypothesis"):
            raise RuntimeError(f"{row['model']} produced a hypothesis; it should not.")
        if row["model"] == "deberta_oracle" and not row["uses_gold_answer"]:
            raise RuntimeError("Oracle NLI row did not record gold-answer use.")


def _require_both_classes(examples, split: str, name: str) -> None:
    labels = {example.coverage_label for example in examples if example.split == split}
    if labels != {"SUFFICIENT", "INSUFFICIENT"}:
        raise RuntimeError(f"{name} ({split}) labels are {labels}, expected both classes.")


def _ids_by_split(examples) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for example in examples:
        grouped.setdefault(example.split, [])
        if example.question_id not in grouped[example.split]:
            grouped[example.split].append(example.question_id)
    return grouped


def _base_row(example: dict[str, Any], model: str, scored: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_id": example["question_id"],
        "retrieval_step": example["retrieval_step"],
        "split": example["split"],
        "model": model,
        **scored,
    }


def _exception_row(exc: Exception, *, uses_gold_answer: bool) -> dict[str, Any]:
    return {
        "raw_score": None,
        "predicted_label": None,
        "latency_ms": None,
        "error": f"exception:{type(exc).__name__}:{exc}",
        "uses_gold_answer": uses_gold_answer,
        "hypothesis": None,
        "conversion_method": None,
        "entailment": None,
        "contradiction": None,
        "neutral": None,
        "candidate_answer": None,
        "raw_output": traceback.format_exc(limit=2),
        "scored": False,
    }


def _append(handle, row: dict[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    handle.flush()


def _completed_keys(path: Path, force: bool) -> set[tuple[str, int]]:
    if force and path.exists():
        path.unlink()
    if not path.exists():
        return set()
    keys = set()
    for row in read_jsonl(path):
        keys.add((row["question_id"], row["retrieval_step"]))
    print(f"Resuming {path.name}: {len(keys)} rows already scored.")
    return keys


def _stage_meta(scorer, *, rss_before, rss_peak, runtime_s, device) -> dict[str, Any]:
    rss_after = process_rss_mb()
    increase = None
    if rss_before is not None and rss_peak is not None:
        increase = rss_peak - rss_before
    return {
        "load_time_s": getattr(scorer, "load_time_s", None),
        "parameter_count": getattr(scorer, "parameter_count", None),
        "revision": getattr(scorer, "revision", None),
        "rss_before_load_mb": rss_before,
        "rss_after_load_mb": rss_after,
        "rss_peak_mb": rss_peak,
        "memory_increase_mb": increase,
        "runtime_s": runtime_s,
        "device": device,
    }


def _stage_for_model(stage_meta: dict[str, Any], model: str) -> dict[str, Any]:
    if model == "minilm":
        return stage_meta.get("minilm", {})
    if model.startswith("deberta"):
        return stage_meta.get("deberta", {})
    if model == "qwen":
        return stage_meta.get("qwen", {})
    return {}


def _update_stage_meta(output_dir: Path, name: str, meta: dict[str, Any]) -> None:
    path = output_dir / "stage_meta.json"
    current = _read_stage_meta(output_dir)
    current[name] = meta
    _write_json(path, current)


def _read_stage_meta(output_dir: Path) -> dict[str, Any]:
    path = output_dir / "stage_meta.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _touch_start(output_dir: Path) -> None:
    path = output_dir / "run_started.json"
    if not path.exists():
        _write_json(path, {"started_epoch_s": time.time()})


def _total_runtime(output_dir: Path) -> float | None:
    path = output_dir / "run_started.json"
    if not path.exists():
        return None
    started = json.loads(path.read_text(encoding="utf-8"))["started_epoch_s"]
    return time.time() - started


def _safe_device() -> str:
    try:
        from stream_a_eval.adapters import torch_device

        return str(torch_device())
    except Exception:  # noqa: BLE001
        return "unknown"


def _hardware() -> dict[str, Any]:
    cpu = platform.processor()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            cpu = cpu or platform.machine()
    cuda = False
    cuda_name = None
    torch_version = None
    try:
        import torch

        torch_version = torch.__version__
        cuda = bool(torch.cuda.is_available())
        if cuda:
            cuda_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {
        "platform": platform.platform(),
        "processor": cpu,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cuda_available": cuda,
        "cuda_device": cuda_name,
        "torch": torch_version,
    }


def _library_versions() -> dict[str, str]:
    versions = {}
    for package in (
        "torch",
        "transformers",
        "sentence-transformers",
        "spacy",
        "scikit-learn",
        "numpy",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _error_samples(rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    samples = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["model"], row["category"])
        if key in seen:
            continue
        seen.add(key)
        samples.append(
            {
                "question_id": row["question_id"],
                "retrieval_step": row["retrieval_step"],
                "model": row["model"],
                "category": row["category"],
                "question": row["question"],
                "ground_truth_coverage_label": row["ground_truth_coverage_label"],
                "predicted_label": row["predicted_label"],
                "explanation": row["explanation"],
            }
        )
        if len(samples) >= limit:
            break
    return samples


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
