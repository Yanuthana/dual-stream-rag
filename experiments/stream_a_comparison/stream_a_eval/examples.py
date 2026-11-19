"""Build retrieval-step examples from cached HotpotQA trajectories.

Labels are the supporting-fact coverage labels already stored on the
trajectories (and recomputed with ``labels.compute_step_label`` as a check).
They are a proxy for evidence sufficiency, not answer correctness.

All steps of a question stay in the split assigned to that question id.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.data_loader import load_gold_json, load_splits
from src.labels import compute_step_label
from src.trajectory_generator import load_trajectories

from stream_a_eval.constants import (
    EVIDENCE_CHAR_LIMIT,
    SEED,
    SMOKE_N_QUESTIONS,
    SMOKE_N_VAL,
)
from stream_a_eval.metrics import coverage_name


@dataclass
class EvidenceExample:
    question_id: str
    retrieval_step: int
    split: str
    question: str
    question_type: str
    gold_answer: str
    evidence: str
    evidence_ids: str
    coverage_label: str
    missing_facts: list[list[Any]]
    covered_facts: list[list[Any]]
    coverage_fraction: float
    truncation_hides_support: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assign_split(question_id: str, splits: dict[str, list[str]]) -> str:
    """Return the single split that contains ``question_id``."""
    hits = [name for name, ids in splits.items() if question_id in set(ids)]
    if len(hits) != 1:
        raise ValueError(
            f"Question {question_id} belongs to {hits or 'no'} splits. "
            "Splits must be a partition by question id."
        )
    return hits[0]


def truncation_hides_support(
    full_evidence: str,
    prefix: str,
    supporting_sentences: list[str],
) -> bool:
    """True when a retrieved supporting sentence falls outside the shared prefix."""
    norm_full = " ".join(full_evidence.split())
    norm_prefix = " ".join(prefix.split())
    for sentence in supporting_sentences:
        normalised = " ".join(sentence.split())
        if normalised and normalised in norm_full and normalised not in norm_prefix:
            return True
    return False


def _supporting_sentences(record: dict[str, Any]) -> list[str]:
    context = {title: sentences for title, sentences in record["context"]}
    texts: list[str] = []
    for title, sent_idx in record["supporting_facts"]:
        sentences = context.get(title, [])
        if sent_idx < len(sentences):
            texts.append(sentences[sent_idx])
    return texts


def iter_examples(
    trajectories: list[dict[str, Any]],
    records_by_id: dict[str, dict[str, Any]],
    splits: dict[str, list[str]],
    *,
    question_ids: set[str] | None = None,
    split_override: dict[str, str] | None = None,
) -> list[EvidenceExample]:
    """Create one example per retrieval step.

    ``gold_answer`` is stored so the oracle NLI stage can build a hypothesis.
    MiniLM and Qwen call sites must not read it.
    """
    examples: list[EvidenceExample] = []
    for trajectory in trajectories:
        question_id = trajectory["question_id"]
        if question_ids is not None and question_id not in question_ids:
            continue
        record = records_by_id.get(question_id)
        if record is None:
            raise KeyError(f"No gold record for trajectory {question_id}.")
        if trajectory.get("answer") != record.get("answer"):
            raise ValueError(f"Answer mismatch for question {question_id}.")
        split = (
            split_override[question_id]
            if split_override is not None
            else assign_split(question_id, splits)
        )
        support_texts = _supporting_sentences(record)
        for step in trajectory["steps"]:
            label = step.get("label") or {}
            if "evidence_sufficient" not in label:
                raise ValueError(
                    f"Trajectory {question_id} step {step.get('step')} has no coverage label."
                )
            recomputed = compute_step_label(
                step["accumulated_evidence"],
                record["supporting_facts"],
                record["context"],
            )
            if recomputed["evidence_sufficient"] != label["evidence_sufficient"]:
                raise ValueError(
                    f"Stored coverage label disagrees with labels.compute_step_label "
                    f"for {question_id} step {step['step']}."
                )
            full_evidence = step["accumulated_evidence"]
            prefix = full_evidence[:EVIDENCE_CHAR_LIMIT]
            examples.append(
                EvidenceExample(
                    question_id=question_id,
                    retrieval_step=int(step["step"]),
                    split=split,
                    question=trajectory["question"],
                    question_type=trajectory.get("type") or record.get("type") or "",
                    gold_answer=record["answer"],
                    evidence=prefix,
                    evidence_ids=" | ".join(step.get("accumulated_doc_ids") or []),
                    coverage_label=coverage_name(bool(label["evidence_sufficient"])),
                    missing_facts=label.get("missing_facts") or [],
                    covered_facts=label.get("covered_facts") or [],
                    coverage_fraction=float(label.get("coverage_fraction") or 0.0),
                    truncation_hides_support=truncation_hides_support(
                        full_evidence, prefix, support_texts
                    ),
                )
            )
    _assert_question_splits(examples)
    return examples


def _assert_question_splits(examples: list[EvidenceExample]) -> None:
    seen: dict[str, str] = {}
    for example in examples:
        previous = seen.get(example.question_id)
        if previous is None:
            seen[example.question_id] = example.split
        elif previous != example.split:
            raise ValueError(
                f"Question {example.question_id} is in both {previous} and {example.split}."
            )


def class_distribution(examples: list[EvidenceExample]) -> dict[str, Any]:
    by_split: dict[str, Counter] = {}
    overall: Counter = Counter()
    questions: dict[str, set[str]] = {}
    for example in examples:
        overall[example.coverage_label] += 1
        by_split.setdefault(example.split, Counter())[example.coverage_label] += 1
        questions.setdefault(example.split, set()).add(example.question_id)
    return {
        "overall": dict(overall),
        "by_split": {name: dict(counts) for name, counts in by_split.items()},
        "n_questions_by_split": {name: len(ids) for name, ids in questions.items()},
        "n_examples": len(examples),
        "n_truncation_hides_support": sum(
            1 for example in examples if example.truncation_hides_support
        ),
    }


def smoke_split_override(
    train_ids: list[str],
    *,
    n_questions: int = SMOKE_N_QUESTIONS,
    n_val: int = SMOKE_N_VAL,
    seed: int = SEED,
) -> dict[str, str]:
    """Sample a smoke set from the training questions only.

    The official validation and test questions are not used to debug the
    pipeline. The smoke threshold split is internal and is not the official
    validation result.
    """
    if len(train_ids) < n_questions:
        raise ValueError(
            f"Need at least {n_questions} training questions for the smoke test."
        )
    rng = random.Random(seed)
    chosen = list(train_ids)
    rng.shuffle(chosen)
    chosen = chosen[:n_questions]
    ordered = list(chosen)
    rng.shuffle(ordered)
    val_ids = set(ordered[:n_val])
    return {
        question_id: ("smoke_val" if question_id in val_ids else "smoke_test")
        for question_id in chosen
    }


def load_experiment_inputs(
    gold_path: Path,
    splits_path: Path,
    trajectory_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[str]]]:
    records = load_gold_json(gold_path)
    splits = load_splits(splits_path)
    trajectories = load_trajectories(trajectory_path)
    records_by_id = {record["_id"]: record for record in records}
    return trajectories, records_by_id, splits


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
