"""Build and check the expanded HotpotQA splits.

Development questions are sampled from the official HotpotQA training
partition. The fresh test is sampled from the official validation partition
after every previously exposed question has been removed. Gold answers and
supporting facts stay on each record for later label generation. They are
listed in ``supervision_only_fields`` and are not controller inputs.

The fresh-test file is written under ``data/expanded/sealed/``.
``src.data_loader.load_gold_json`` refuses that directory unless the caller
passes ``allow_sealed=True``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import yaml

from src.data_loader import get_supporting_sentences, load_gold_json

ROOT = Path(__file__).resolve().parents[1]
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
TRAIN_SHARDS = (
    "hotpot_qa-train-00000-of-00002.arrow",
    "hotpot_qa-train-00001-of-00002.arrow",
)
VALIDATION_SHARD = "hotpot_qa-validation.arrow"

PROTOTYPE_SHA256 = {
    "data/hotpot_n100_seed42.gold.json":
        "3fcdb4fbc9487aadf8b5ca5619221e2420e489c63f60b03f02c430689b176da2",
    "data/splits_n100_seed42.json":
        "fa43d7d59140c62d2d16f8b16f9da86d6c9f5e2a4bddc6e6f000fa4cb1ef47cd",
    "data/hotpot_n200_seed42.gold.json":
        "44b5ae02129d5e6d621024c373708f9fc3223e0c9f95df6d2f145a8b5aa05f0a",
    "data/splits.json":
        "892ce58b1074aff4bef92b6b8f1efd2868b5479eda7fd0ab2a21e9d456036ec7",
    "data/hotpot_n200_seed42.gold.manifest.json":
        "22a2c5dcf8a12021659cf02923b88a3e16536b374e9b469fc9eb1c295f045dea",
}

PURPOSE_ORDER = (
    "halt_gap_validation",
    "prototype_training_n100",
    "prototype_validation_n100",
    "prototype_testing_n100",
    "prototype_training_n200",
    "prototype_validation_n200",
    "prototype_testing_n200",
    "stream_a_comparison_train",
    "stream_a_comparison_validation",
    "stream_a_comparison_test",
    "stream_a_smoke",
    "sentence_level_stream_a",
    "nano_jev_experiment",
    "nano_jev_calibration_overlap",
    "nano_jev_indist_test_overlap",
    "threshold_optimisation_poc",
    "threshold_optimisation_stream_a",
    "threshold_optimisation_nano_jev",
    "threshold_optimisation_jev",
    "jev_controller_training",
    "jev_validation_diagnostics",
    "jev_test_evaluation",
    "stream_b_controller_training",
    "stream_b_ablation_train",
    "stream_b_ablation_validation",
    "qualitative_error_analysis",
    "jev_debug_probe",
)

ID_VALUE_RE = re.compile(r'"((?:5)[0-9a-f]{23})"')
SUPERVISION_FIELDS = ["answer", "supporting_facts"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalise_question(text: str) -> str:
    """Lowercase, drop punctuation, and collapse whitespace."""
    lowered = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def token_set(normalised: str) -> frozenset[str]:
    return frozenset(token for token in normalised.split(" ") if token)


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if intersection == 0:
        return 0.0
    return intersection / (len(left) + len(right) - intersection)


def too_similar(
    tokens: frozenset[str],
    others: list[frozenset[str]],
    threshold: float,
) -> bool:
    if not tokens:
        return False
    for other in others:
        if jaccard(tokens, other) >= threshold:
            return True
    return False


def reuse_role(
    *,
    in_n100_train: bool,
    in_n100_val: bool,
    in_n100_test: bool,
    in_n200_val: bool,
    in_n200_test: bool,
) -> str:
    """Decide whether an exposed question may be reused.

    A question that was ever evaluated as a held-out test question stays out
    of the new training and validation sets, even if a later prototype also
    used it for training. Validation questions stay in validation. The
    original 60-question training set stays in training.
    """
    if in_n100_test or in_n200_test:
        return "quarantined"
    if in_n100_val or in_n200_val:
        return "validation"
    if in_n100_train:
        return "train"
    return "quarantined"


def ordered_purposes(purposes: set[str]) -> list[str]:
    known = [name for name in PURPOSE_ORDER if name in purposes]
    extra = sorted(purposes.difference(PURPOSE_ORDER))
    return known + extra


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise SystemExit(f"Configuration at {path} is not a mapping.")
    return config


def find_arrow_dir(revision: str) -> Path:
    """Locate the cached HotpotQA distractor arrow files for one revision."""
    roots = [Path.home() / ".cache" / "huggingface" / "datasets"]
    custom = Path.home() / ".cache" / "huggingface" / "datasets"
    if custom not in roots:
        roots.append(custom)
    matches: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        matches.extend(
            path.parent
            for path in root.glob(
                f"hotpotqa___hotpot_qa/distractor/*/{revision}/{VALIDATION_SHARD}"
            )
        )
    if not matches:
        raise SystemExit(
            "HotpotQA distractor cache was not found for revision "
            f"{revision}. Restore it with:\n"
            '  python -c "from datasets import load_dataset; '
            "load_dataset('hotpotqa/hotpot_qa', 'distractor')\""
        )
    return matches[0]


def read_arrow(path: Path) -> pa.Table:
    with pa.memory_map(str(path), "r") as source:
        return ipc.open_stream(source).read_all()


def _invalid_reason(row: dict[str, Any]) -> str | None:
    if not str(row.get("question", "")).strip():
        return "empty_question"
    if not str(row.get("answer", "")).strip():
        return "empty_answer"
    supporting = row.get("supporting_facts") or {}
    titles = list(supporting.get("title") or [])
    sent_ids = list(supporting.get("sent_id") or [])
    if len(titles) != len(sent_ids):
        return "supporting_fact_length_mismatch"
    if len(titles) < 2:
        return "too_few_supporting_facts"
    context = row.get("context") or {}
    ctx_titles = list(context.get("title") or [])
    sentences = list(context.get("sentences") or [])
    if not ctx_titles or len(ctx_titles) != len(sentences):
        return "missing_context"
    if len(ctx_titles) != len(set(ctx_titles)):
        return "duplicate_context_title"
    by_title = {title: sents for title, sents in zip(ctx_titles, sentences)}
    for title, sent_id in zip(titles, sent_ids):
        sent_id = int(sent_id)
        pool = by_title.get(title)
        if pool is None or sent_id < 0 or sent_id >= len(pool):
            return "invalid_supporting_fact"
    question_type = row.get("type")
    if question_type not in {"bridge", "comparison"}:
        return "unexpected_type"
    return None


def scan_split(table: pa.Table, partition: str, shard: str) -> dict[str, Any]:
    """Read one arrow shard and keep only the fields sampling needs."""
    rows: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_text: dict[str, str] = {}
    duplicate_ids = 0
    duplicate_text = 0
    for batch in table.to_batches(max_chunksize=512):
        batch_rows = batch.to_pylist()
        for raw in batch_rows:
            type_counts[str(raw.get("type"))] += 1
            level_counts[str(raw.get("level"))] += 1
            reason = _invalid_reason(raw)
            question_id = str(raw.get("id", ""))
            if question_id in seen_ids:
                duplicate_ids += 1
                reasons["duplicate_id"] += 1
                continue
            seen_ids.add(question_id)
            if reason is not None:
                reasons[reason] += 1
                continue
            normalised = normalise_question(str(raw["question"]))
            if normalised in seen_text:
                duplicate_text += 1
                reasons["duplicate_normalised_question"] += 1
                continue
            seen_text[normalised] = question_id
            rows.append(
                {
                    "id": question_id,
                    "question": str(raw["question"]),
                    "normalised": normalised,
                    "type": str(raw["type"]),
                    "level": str(raw["level"]),
                    "partition": partition,
                    "shard": shard,
                }
            )
            reasons["eligible"] += 1
    return {
        "rows": rows,
        "reasons": reasons,
        "type_counts": type_counts,
        "level_counts": level_counts,
        "n_rows": sum(type_counts.values()),
        "duplicate_ids": duplicate_ids,
        "duplicate_text": duplicate_text,
    }


def load_source(arrow_dir: Path) -> dict[str, Any]:
    train_parts = [scan_split(read_arrow(arrow_dir / name), "train", name) for name in TRAIN_SHARDS]
    validation = scan_split(read_arrow(arrow_dir / VALIDATION_SHARD), "validation", VALIDATION_SHARD)
    train_rows: list[dict[str, Any]] = []
    train_reasons: Counter[str] = Counter()
    train_types: Counter[str] = Counter()
    train_levels: Counter[str] = Counter()
    n_rows = 0
    seen_train_ids: set[str] = set()
    seen_train_text: set[str] = set()
    cross_shard_duplicate_ids = 0
    cross_shard_duplicate_text = 0
    for part in train_parts:
        train_reasons.update(part["reasons"])
        train_types.update(part["type_counts"])
        train_levels.update(part["level_counts"])
        n_rows += part["n_rows"]
        for row in part["rows"]:
            if row["id"] in seen_train_ids:
                cross_shard_duplicate_ids += 1
                train_reasons["duplicate_id"] += 1
                train_reasons["eligible"] -= 1
                continue
            if row["normalised"] in seen_train_text:
                cross_shard_duplicate_text += 1
                train_reasons["duplicate_normalised_question"] += 1
                train_reasons["eligible"] -= 1
                continue
            seen_train_ids.add(row["id"])
            seen_train_text.add(row["normalised"])
            train_rows.append(row)
    return {
        "train_rows": train_rows,
        "validation_rows": validation["rows"],
        "train_reasons": train_reasons,
        "validation_reasons": validation["reasons"],
        "train_types": train_types,
        "train_levels": train_levels,
        "validation_types": validation["type_counts"],
        "validation_levels": validation["level_counts"],
        "train_n": n_rows,
        "validation_n": validation["n_rows"],
        "train_duplicate_ids": sum(part["duplicate_ids"] for part in train_parts) + cross_shard_duplicate_ids,
        "validation_duplicate_ids": validation["duplicate_ids"],
        "train_duplicate_text": sum(part["duplicate_text"] for part in train_parts) + cross_shard_duplicate_text,
        "validation_duplicate_text": validation["duplicate_text"],
    }


def materialise_ids(arrow_dir: Path, wanted: dict[str, set[str]]) -> dict[str, dict[str, Any]]:
    """Load full records for the selected ids from each shard."""
    found: dict[str, dict[str, Any]] = {}
    shards = {
        "train": TRAIN_SHARDS,
        "validation": (VALIDATION_SHARD,),
    }
    for partition, names in shards.items():
        needed = wanted.get(partition, set())
        if not needed:
            continue
        remaining = set(needed)
        for name in names:
            if not remaining:
                break
            table = read_arrow(arrow_dir / name)
            for batch in table.to_batches(max_chunksize=256):
                if not remaining:
                    break
                for raw in batch.to_pylist():
                    question_id = str(raw.get("id", ""))
                    if question_id not in remaining:
                        continue
                    found[question_id] = raw
                    remaining.remove(question_id)
        if remaining:
            raise SystemExit(
                f"{len(remaining)} {partition} questions were selected but not found "
                f"in the arrow cache. First missing id: {sorted(remaining)[0]}"
            )
    return found


def as_record(raw: dict[str, Any], *, partition: str, split: str, usage: list[str], reused: bool) -> dict[str, Any]:
    supporting = raw["supporting_facts"]
    context = raw["context"]
    return {
        "_id": str(raw["id"]),
        "question": str(raw["question"]),
        "answer": str(raw["answer"]),
        "type": raw.get("type"),
        "level": raw.get("level"),
        "supporting_facts": [
            [str(title), int(sent_id)]
            for title, sent_id in zip(supporting["title"], supporting["sent_id"])
        ],
        "context": [
            [str(title), [str(sentence) for sentence in sentences]]
            for title, sentences in zip(context["title"], context["sentences"])
        ],
        "original_partition": partition,
        "experimental_split": split,
        "previous_usage": list(usage),
        "reused": reused,
        "supervision_only_fields": list(SUPERVISION_FIELDS),
    }


def prototype_record(record: dict[str, Any], *, split: str, usage: list[str]) -> dict[str, Any]:
    """Copy a prototype gold row and attach provenance. The prototype file is not modified."""
    return {
        "_id": record["_id"],
        "question": record["question"],
        "answer": record["answer"],
        "type": record.get("type"),
        "level": record.get("level"),
        "supporting_facts": record["supporting_facts"],
        "context": record["context"],
        "original_partition": "validation",
        "experimental_split": split,
        "previous_usage": list(usage),
        "reused": True,
        "supervision_only_fields": list(SUPERVISION_FIELDS),
    }


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def collect_json_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                ids.update(ID_VALUE_RE.findall(line))
        return ids
    text = path.read_text(encoding="utf-8", errors="ignore")
    ids.update(ID_VALUE_RE.findall(text))
    return ids


def build_exposure(root: Path) -> dict[str, Any]:
    """Collect every question id this project has already used, and why."""
    n100 = read_json(root / "data" / "splits_n100_seed42.json")
    n200 = read_json(root / "data" / "splits.json")
    n100_train, n100_val, n100_test = set(n100["train"]), set(n100["val"]), set(n100["test"])
    n200_train, n200_val, n200_test = set(n200["train"]), set(n200["val"]), set(n200["test"])
    if n100_train & n100_val or n100_train & n100_test or n100_val & n100_test:
        raise SystemExit("The 100-question prototype splits overlap.")
    if n200_train & n200_val or n200_train & n200_test or n200_val & n200_test:
        raise SystemExit("The 200-question prototype splits overlap.")
    if n200_train != n100_train | n100_val | n100_test:
        raise SystemExit("The 200-question training split is not the original 100 questions.")
    if len(n100_train) != 60 or len(n100_val) != 20 or len(n100_test) != 20:
        raise SystemExit("The 100-question split is not 60/20/20.")
    if len(n200_train) != 100 or len(n200_val) != 40 or len(n200_test) != 60:
        raise SystemExit("The 200-question split is not 100/40/60.")

    purposes: dict[str, set[str]] = {}

    def add(ids: set[str] | list[str], purpose: str) -> None:
        for question_id in ids:
            purposes.setdefault(question_id, set()).add(purpose)

    add(n100_train, "prototype_training_n100")
    add(n100_val, "prototype_validation_n100")
    add(n100_test, "prototype_testing_n100")
    add(n200_train, "prototype_training_n200")
    add(n200_val, "prototype_validation_n200")
    add(n200_test, "prototype_testing_n200")
    add(n100_val, "threshold_optimisation_poc")
    add(n100_val, "threshold_optimisation_stream_a")
    add(n100_val, "threshold_optimisation_nano_jev")
    add(n200_val, "threshold_optimisation_jev")
    add(n200_train, "jev_controller_training")
    add(n200_train, "jev_validation_diagnostics")
    add(n200_val, "jev_validation_diagnostics")
    add(n200_test, "jev_test_evaluation")
    add(n100_train, "stream_b_controller_training")
    add(n200_train, "stream_b_ablation_train")
    add(n200_val, "stream_b_ablation_validation")

    comparison = read_json(root / "experiments" / "stream_a_comparison" / "dataset_manifest.json")
    by_split = comparison["question_ids_by_split"]
    add(by_split["train"], "stream_a_comparison_train")
    add(by_split["val"], "stream_a_comparison_validation")
    add(by_split["test"], "stream_a_comparison_test")
    add(set().union(*by_split.values()), "sentence_level_stream_a")

    nano = read_json(root / "experiments" / "stream_a_nano_jev" / "dataset_manifest.json")
    nano_ids = set().union(*nano["question_ids_by_split"].values())
    add(nano_ids, "nano_jev_experiment")
    audit = read_json(root / "experiments" / "stream_a_nano_jev" / "contamination_audit.json")
    add(audit["overlap_nano_jev_calib"]["ids"], "nano_jev_calibration_overlap")
    add(audit["overlap_nano_jev_indist_test"]["ids"], "nano_jev_indist_test_overlap")

    smoke = read_json(root / "experiments" / "stream_a_comparison" / "smoke" / "dataset_manifest.json")
    add(smoke["smoke_override"].keys(), "stream_a_smoke")

    qualitative: set[str] = set()
    review = root / "experiments" / "stream_a_comparison" / "manual_semantic_review.csv"
    with review.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            qualitative.add(row["question_id"])
    findings = (root / "reports" / "poc_findings.md").read_text(encoding="utf-8")
    qualitative.update(re.findall(r"(?<![0-9a-f])5[0-9a-f]{23}(?![0-9a-f])", findings))
    add(qualitative, "qualitative_error_analysis")

    halt_path = root.parent / "HALT" / "experiments" / "gap_validation_n100" / "selected_question_ids.json"
    if halt_path.is_file():
        add(read_json(halt_path)["question_ids"], "halt_gap_validation")

    debug_ids: list[str] = []
    trajectory = root / "outputs" / "trajectories" / "normal" / "trajectories.jsonl"
    with trajectory.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            debug_ids.append(json.loads(line)["question_id"])
            if len(debug_ids) == 20:
                break
    add(debug_ids, "jev_debug_probe")

    known = set(purposes)
    scanned_files: list[str] = []
    extra_hits: dict[str, list[str]] = {}
    scan_roots = [
        root / "data",
        root / "experiments",
        root / "outputs",
        root / "reports",
    ]
    for scan_root in scan_roots:
        for path in scan_root.rglob("*"):
            if not path.is_file():
                continue
            if "hf_cache" in path.parts or "expanded" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix not in {".json", ".jsonl", ".csv", ".md", ".txt"}:
                continue
            scanned_files.append(str(path.relative_to(root)))
            for question_id in collect_json_ids(path):
                if question_id not in known:
                    extra_hits.setdefault(question_id, []).append(str(path.relative_to(root)))

    questions = read_json(root / "data" / "hotpot_n200_seed42.gold.json")
    question_text = {row["_id"]: row["question"] for row in questions}
    registry: dict[str, Any] = {}
    for question_id, purpose_set in sorted(purposes.items()):
        role = reuse_role(
            in_n100_train=question_id in n100_train,
            in_n100_val=question_id in n100_val,
            in_n100_test=question_id in n100_test,
            in_n200_val=question_id in n200_val,
            in_n200_test=question_id in n200_test,
        )
        if role == "train":
            justification = (
                "Original 60-question prototype training set. It was never a "
                "held-out test set. Reused in the expanded training split. "
                "Official partition is validation, which is recorded on the row."
            )
        elif role == "validation":
            justification = (
                "Used to choose thresholds or as prototype validation, and not "
                "as a held-out test set. Reused in the expanded validation split. "
                "Official partition is validation."
            )
        else:
            justification = (
                "Previously evaluated as a held-out test question. Excluded from "
                "the expanded training, validation, and fresh-test splits."
            )
        registry[question_id] = {
            "question_id": question_id,
            "question": question_text.get(question_id),
            "official_partition": "validation",
            "purposes": ordered_purposes(purpose_set),
            "reuse": role,
            "reuse_justification": justification,
            "excluded_from_fresh_test": True,
        }

    return {
        "registry": registry,
        "n100": {"train": n100["train"], "val": n100["val"], "test": n100["test"]},
        "n200": {"train": n200["train"], "val": n200["val"], "test": n200["test"]},
        "extra_id_hits": extra_hits,
        "scanned_file_count": len(scanned_files),
        "qualitative_ids": sorted(qualitative),
        "debug_ids": debug_ids,
    }


def nano_jev_ids(train_ids: list[str], validation_ids: list[str], config: dict[str, Any]) -> dict[str, set[str]]:
    """Reproduce Nano-JEV's published HotpotQA preset without loading the model."""
    nano = config["nano_jev"]
    seed = int(nano["shuffle_seed"])
    train_count = int(nano["train_count"])
    calib_start, calib_end = nano["calibration_range"]
    test_start, test_end = nano["indist_test_range"]
    train_perm = np.random.default_rng(seed).permutation(len(train_ids))
    val_perm = np.random.default_rng(seed).permutation(len(validation_ids))
    return {
        "train": {train_ids[int(index)] for index in train_perm[:train_count]},
        "calibration": {validation_ids[int(index)] for index in val_perm[calib_start:calib_end]},
        "indist_test": {validation_ids[int(index)] for index in val_perm[test_start:test_end]},
    }


def take_from_shuffled(
    refs: list[dict[str, Any]],
    need: int,
    blocked_norms: set[str],
    blocked_tokens: list[frozenset[str]],
    threshold: float,
) -> tuple[list[dict[str, Any]], int, int]:
    accepted: list[dict[str, Any]] = []
    rejected_exact = 0
    rejected_near = 0
    for ref in refs:
        if ref["normalised"] in blocked_norms:
            rejected_exact += 1
            continue
        tokens = token_set(ref["normalised"])
        if too_similar(tokens, blocked_tokens, threshold):
            rejected_near += 1
            continue
        accepted.append(ref)
        blocked_norms.add(ref["normalised"])
        blocked_tokens.append(tokens)
        if len(accepted) == need:
            break
    if len(accepted) != need:
        raise SystemExit(f"Needed {need} questions after filtering but accepted {len(accepted)}.")
    return accepted, rejected_exact, rejected_near


def select_questions(source: dict[str, Any], exposure: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Draw the expanded splits. Scores and controller outputs are not inputs."""
    registry: dict[str, Any] = exposure["registry"]
    threshold = float(config["near_duplicate_jaccard"])
    seed = int(config["seed"])
    train_n = int(config["counts"]["train"])
    val_n = int(config["counts"]["validation"])
    test_n = int(config["counts"]["test"])

    reused_train = [item["question_id"] for item in registry.values() if item["reuse"] == "train"]
    reused_val = [item["question_id"] for item in registry.values() if item["reuse"] == "validation"]
    quarantined = [item["question_id"] for item in registry.values() if item["reuse"] == "quarantined"]
    # Preserve the historical order rather than the sorted registry order.
    n100_train = exposure["n100"]["train"]
    n100_val = exposure["n100"]["val"]
    n200_val = exposure["n200"]["val"]
    reused_train = [question_id for question_id in n100_train if question_id in set(reused_train)]
    reused_val = [question_id for question_id in n100_val + n200_val if question_id in set(reused_val)]
    if len(reused_train) >= train_n or len(reused_val) >= val_n:
        raise SystemExit("Reused questions already fill a development split.")

    exposed_ids = set(registry)
    exposed_norms = {normalise_question(item["question"]) for item in registry.values() if item["question"]}
    validation_norms = {row["normalised"] for row in source["validation_rows"]}
    # Nano-JEV's shuffle is over the full official split, including rows that
    # fail the eligibility filter. Callers pass that full id order.
    validation_ids = source["validation_ids_in_order"]
    train_ids = source["train_ids_in_order"]
    nano = nano_jev_ids(train_ids, validation_ids, config)
    nano_blocked = nano["calibration"] | nano["indist_test"]

    blocked_norms = set(exposed_norms)
    blocked_tokens = [token_set(norm) for norm in exposed_norms]
    # Drop official-training questions whose text is an exact copy of an
    # official-validation question before the shuffle. Those strings are not
    # left in the block set, because the fresh test is drawn from validation
    # and would otherwise reject every candidate as a copy of itself.
    text_overlap_with_validation = 0
    train_pool = []
    for row in source["train_rows"]:
        if row["id"] in exposed_ids or row["normalised"] in exposed_norms:
            continue
        if row["normalised"] in validation_norms:
            text_overlap_with_validation += 1
            continue
        train_pool.append(row)
    train_order = list(train_pool)
    random.Random(seed).shuffle(train_order)
    new_train, train_exact, train_near = take_from_shuffled(
        train_order,
        train_n - len(reused_train),
        blocked_norms,
        blocked_tokens,
        threshold,
    )
    # The walk above consumed the front of the same shuffled pool. Continue
    # from the remaining tail so validation does not redraw training questions.
    used = {row["id"] for row in new_train}
    val_order = [row for row in train_order if row["id"] not in used]
    new_val, val_exact, val_near = take_from_shuffled(
        val_order,
        val_n - len(reused_val),
        blocked_norms,
        blocked_tokens,
        threshold,
    )

    nano_norms = {
        row["normalised"]
        for row in source["validation_rows"]
        if row["id"] in nano_blocked
    }
    for norm in nano_norms:
        if norm not in blocked_norms:
            blocked_norms.add(norm)
            blocked_tokens.append(token_set(norm))

    test_pool = [
        row for row in source["validation_rows"]
        if row["id"] not in exposed_ids and row["id"] not in nano_blocked
    ]
    test_order = list(test_pool)
    random.Random(seed).shuffle(test_order)
    new_test, test_exact, test_near = take_from_shuffled(
        test_order,
        test_n,
        blocked_norms,
        blocked_tokens,
        threshold,
    )

    selected_dev_ids = {row["id"] for row in new_train + new_val}
    return {
        "reused_train": reused_train,
        "reused_val": reused_val,
        "quarantined": quarantined,
        "new_train": new_train,
        "new_val": new_val,
        "new_test": new_test,
        "train_ids": reused_train + [row["id"] for row in new_train],
        "val_ids": reused_val + [row["id"] for row in new_val],
        "test_ids": [row["id"] for row in new_test],
        "rejected_exact": {
            "train": train_exact,
            "validation": val_exact,
            "test": test_exact,
        },
        "rejected_near": {
            "train": train_near,
            "validation": val_near,
            "test": test_near,
        },
        "nano_train_overlap_new_development": len(selected_dev_ids & nano["train"]),
        "nano_calibration_n": len(nano["calibration"]),
        "nano_indist_test_n": len(nano["indist_test"]),
        "nano_blocked_not_already_exposed": len(nano_blocked - exposed_ids),
        "exposed_n": len(exposed_ids),
        "train_pool_n": len(train_pool),
        "test_pool_n": len(test_pool),
        "train_text_overlap_with_validation": text_overlap_with_validation,
    }


def full_id_order(arrow_dir: Path) -> dict[str, list[str]]:
    """Official row order, including rows that later fail the eligibility filter."""
    def ids_of(names: tuple[str, ...]) -> list[str]:
        collected: list[str] = []
        for name in names:
            table = read_arrow(arrow_dir / name)
            collected.extend(str(value) for value in table.column("id").to_pylist())
        return collected

    return {
        "train": ids_of(TRAIN_SHARDS),
        "validation": ids_of((VALIDATION_SHARD,)),
    }


def prepare_dataset(config_path: Path, *, force: bool) -> dict[str, Any]:
    root = ROOT
    config = load_config(config_path)
    assert_prototype_unchanged(root)
    outputs = {name: root / relative for name, relative in config["outputs"].items() if name != "report"}
    if all(path.exists() for path in outputs.values()) and not force:
        print("Expanded dataset already exists. Use --force to rebuild it.")
        for name, path in outputs.items():
            print(f"  {name}: {path.relative_to(root)}")
        return {"status": "unchanged"}

    arrow_dir = find_arrow_dir(config["dataset"]["revision"])
    print(f"Reading HotpotQA distractor revision {config['dataset']['revision']}")
    print(f"Arrow cache: {arrow_dir}")
    id_order = full_id_order(arrow_dir)
    source = load_source(arrow_dir)
    source["train_ids_in_order"] = id_order["train"]
    source["validation_ids_in_order"] = id_order["validation"]
    if len(id_order["train"]) != source["train_n"] or len(id_order["validation"]) != source["validation_n"]:
        raise SystemExit("Arrow id count does not match the scanned row count.")

    exposure = build_exposure(root)
    extra = _classify_extra_ids(exposure["extra_id_hits"], set(id_order["train"]), set(id_order["validation"]))
    if extra["real"]:
        raise SystemExit(
            "Artifact scan found exposed HotpotQA ids that are not in the prototype "
            f"registry: {sorted(extra['real'])[:10]}"
        )
    selection = select_questions(source, exposure, config)
    _assert_selection_disjoint(selection, exposure)

    print(
        f"Materialising {len(selection['new_train']) + len(selection['new_val'])} "
        f"development questions and {len(selection['new_test'])} test questions."
    )
    raw_rows = materialise_ids(
        arrow_dir,
        {
            "train": {row["id"] for row in selection["new_train"] + selection["new_val"]},
            "validation": {row["id"] for row in selection["new_test"]},
        },
    )
    prototype = {
        row["_id"]: row
        for row in read_json(root / "data" / "hotpot_n200_seed42.gold.json")
    }
    registry = exposure["registry"]
    train_records = [
        prototype_record(prototype[question_id], split="train", usage=registry[question_id]["purposes"])
        for question_id in selection["reused_train"]
    ]
    train_records.extend(
        as_record(raw_rows[row["id"]], partition="train", split="train", usage=[], reused=False)
        for row in selection["new_train"]
    )
    val_records = [
        prototype_record(prototype[question_id], split="validation", usage=registry[question_id]["purposes"])
        for question_id in selection["reused_val"]
    ]
    val_records.extend(
        as_record(raw_rows[row["id"]], partition="train", split="validation", usage=[], reused=False)
        for row in selection["new_val"]
    )
    test_records = [
        as_record(raw_rows[row["id"]], partition="validation", split="test", usage=[], reused=False)
        for row in selection["new_test"]
    ]
    _assert_records_match_ids(train_records, selection["train_ids"])
    _assert_records_match_ids(val_records, selection["val_ids"])
    _assert_records_match_ids(test_records, selection["test_ids"])
    _assert_reused_text_matches_source(train_records + val_records, source["validation_rows"])

    manifest = _manifest(config, arrow_dir, source, exposure, selection, extra)
    _write_outputs(root, config, exposure, manifest, train_records, val_records, test_records)
    assert_prototype_unchanged(root)
    written = {
        "train": len(train_records),
        "validation": len(val_records),
        "test": len(test_records),
    }
    print(
        "Wrote expanded splits — "
        f"train {written['train']}, validation {written['validation']}, "
        f"fresh test {written['test']}."
    )
    return {"status": "written", "counts": written, "manifest": manifest}


def _classify_extra_ids(
    hits: dict[str, list[str]],
    train_ids: set[str],
    validation_ids: set[str],
) -> dict[str, Any]:
    real = {question_id: paths for question_id, paths in hits.items() if question_id in train_ids or question_id in validation_ids}
    noise = {question_id: paths for question_id, paths in hits.items() if question_id not in real}
    return {"real": real, "noise_n": len(noise)}


def _assert_selection_disjoint(selection: dict[str, Any], exposure: dict[str, Any]) -> None:
    train, val, test = set(selection["train_ids"]), set(selection["val_ids"]), set(selection["test_ids"])
    if train & val or train & test or val & test:
        raise SystemExit("Selected splits overlap.")
    exposed = set(exposure["registry"])
    if test & exposed:
        raise SystemExit("Fresh test contains a previously exposed question.")
    quarantined = set(selection["quarantined"])
    if quarantined & train or quarantined & val or quarantined & test:
        raise SystemExit("A previously evaluated test question entered a new split.")


def _assert_records_match_ids(records: list[dict[str, Any]], ids: list[str]) -> None:
    if [record["_id"] for record in records] != ids:
        raise SystemExit("Materialised records are not in the selected order.")


def _assert_reused_text_matches_source(records: list[dict[str, Any]], validation_rows: list[dict[str, Any]]) -> None:
    by_id = {row["id"]: row["question"] for row in validation_rows}
    for record in records:
        if not record["reused"]:
            continue
        source_question = by_id.get(record["_id"])
        if source_question != record["question"]:
            raise SystemExit(
                f"Reused question {record['_id']} does not match the cached validation text."
            )


def _manifest(
    config: dict[str, Any],
    arrow_dir: Path,
    source: dict[str, Any],
    exposure: dict[str, Any],
    selection: dict[str, Any],
    extra: dict[str, Any],
) -> dict[str, Any]:
    def counts_for(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
        return dict(Counter(row[key] for row in rows))

    new_train = selection["new_train"]
    new_val = selection["new_val"]
    new_test = selection["new_test"]
    return {
        "dataset": config["dataset"]["name"],
        "subset": config["dataset"]["subset"],
        "revision": config["dataset"]["revision"],
        "arrow_cache": str(arrow_dir),
        "seed": int(config["seed"]),
        "near_duplicate_jaccard": float(config["near_duplicate_jaccard"]),
        "sampling": (
            "Reused questions keep their historical order: the original 60 "
            "prototype training questions, then the original 20 prototype "
            "validation questions followed by the 40-question JEV validation "
            "set. Newly sampled development questions are a random.Random(seed) "
            "shuffle of eligible official-training questions, walking that "
            "shuffle first for the remaining training quota and then for the "
            "remaining validation quota. The fresh test is an independent "
            "random.Random(seed) shuffle of eligible official-validation "
            "questions. Eligibility requires a non-empty question and answer, "
            "at least two supporting facts, resolvable sentence indices, and a "
            "bridge or comparison type. Exact normalised question text and "
            "token Jaccard at or above the configured threshold are rejected. "
            "No JEV score, controller prediction, or previous metric is read."
        ),
        "reuse_policy": (
            "The original 60 training questions are reused in training. The "
            "original 20 validation questions and the 40 JEV validation "
            "questions are reused in validation. The 20 original test questions "
            "and the 60 JEV test questions are quarantined: they are not copied "
            "into training, validation, or the fresh test. Reused questions "
            "come from the official validation partition; that exception is "
            "stored on each row as original_partition."
        ),
        "fresh_test_safeguard": (
            "data/expanded/sealed/fresh_test.json is held out. load_gold_json "
            "rejects any path under a directory named sealed unless "
            "allow_sealed=True. Do not generate trajectories, JEV scores, or "
            "controller decisions for these questions during development."
        ),
        "supervision_only_fields": SUPERVISION_FIELDS,
        "population": {
            "train_rows": source["train_n"],
            "validation_rows": source["validation_n"],
            "train_type_counts": dict(source["train_types"]),
            "train_level_counts": dict(source["train_levels"]),
            "validation_type_counts": dict(source["validation_types"]),
            "validation_level_counts": dict(source["validation_levels"]),
            "train_drop_reasons": dict(source["train_reasons"]),
            "validation_drop_reasons": dict(source["validation_reasons"]),
            "level_note": (
                "The cached official training split has easy, medium, and hard "
                "labels. Every row of this Hugging Face distractor validation "
                "revision is stored as level 'hard'. That label is preserved "
                "and is not treated as a real difficulty distribution."
            ),
        },
        "counts": {
            "train": len(selection["train_ids"]),
            "validation": len(selection["val_ids"]),
            "test": len(selection["test_ids"]),
            "reused_train": len(selection["reused_train"]),
            "reused_validation": len(selection["reused_val"]),
            "newly_sampled_train": len(new_train),
            "newly_sampled_validation": len(new_val),
            "newly_sampled_test": len(new_test),
            "quarantined_not_reused": len(selection["quarantined"]),
        },
        "new_question_type_counts": {
            "train": counts_for(new_train, "type"),
            "validation": counts_for(new_val, "type"),
            "test": counts_for(new_test, "type"),
        },
        "new_question_level_counts": {
            "train": counts_for(new_train, "level"),
            "validation": counts_for(new_val, "level"),
            "test": counts_for(new_test, "level"),
        },
        "rejections": {
            "exact_normalised_text": selection["rejected_exact"],
            "near_duplicate": selection["rejected_near"],
            "train_text_identical_to_a_validation_question": selection[
                "train_text_overlap_with_validation"
            ],
        },
        "exposure": {
            "previously_exposed": selection["exposed_n"],
            "excluded_from_fresh_test": selection["exposed_n"],
            "previously_reserved_unused": 0,
            "artifact_scan_files": exposure["scanned_file_count"],
            "extra_real_ids": sorted(extra["real"]),
            "scan_noise_strings": extra["noise_n"],
            "nano_jev_calibration": selection["nano_calibration_n"],
            "nano_jev_indist_test": selection["nano_indist_test_n"],
            "nano_jev_validation_ids_excluded_beyond_project_exposure": selection[
                "nano_blocked_not_already_exposed"
            ],
            "new_development_overlap_with_nano_jev_train": selection[
                "nano_train_overlap_new_development"
            ],
        },
        "pools": {
            "eligible_official_train_after_exposure_filter": selection["train_pool_n"],
            "eligible_official_validation_after_exposure_and_nano_filter": selection["test_pool_n"],
        },
        "question_ids": {
            "train": selection["train_ids"],
            "validation": selection["val_ids"],
            "test": selection["test_ids"],
            "quarantined": selection["quarantined"],
        },
        "limitations": [
            "TypeSafe JEV (jev-latest / jev-1.14) is an external API model. This repository does not contain its training corpus, so absence of those questions from the fresh test cannot be guaranteed.",
            "Nano-JEV v1.0 was not fine-tuned here. Its published training subset of 6,000 official-training questions was not used as a sampling filter. The overlap count is reported. Its 500 calibration and 500 in-distribution validation questions are excluded from the fresh test.",
            "No experiment in this repository is named as a separate confirmation set. The JEV evaluation that scored the 60-question prototype test is the completed held-out confirmation run, and those questions are quarantined.",
            "Sentence-level Stream A comparison used the original 100 questions. There is no separate sentence-selection id list.",
            "The 200-question prototype reserved 40 validation and 60 test questions, and both groups were later used. No named reserved-but-unused question list remains.",
            "Hugging Face distractor validation revision 1908d6af stores level='hard' for all 7,405 questions. Difficulty labels on reused and fresh-test questions are preserved as stored and are not informative.",
        ],
    }


def _write_outputs(
    root: Path,
    config: dict[str, Any],
    exposure: dict[str, Any],
    manifest: dict[str, Any],
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
) -> None:
    def dump(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    outputs = config["outputs"]
    dump(root / outputs["train"], train_records)
    dump(root / outputs["validation"], val_records)
    test_path = root / outputs["fresh_test"]
    dump(test_path, test_records)
    sealed_note = test_path.parent / "SEALED"
    sealed_note.write_text(
        "This directory holds the fresh test split.\n"
        "Do not generate retrieval trajectories, JEV scores, controller\n"
        "predictions, or threshold choices from these questions during\n"
        "development. src.data_loader.load_gold_json refuses this directory\n"
        "unless allow_sealed=True.\n",
        encoding="utf-8",
    )
    registry_payload = {
        "description": (
            "Every HotpotQA question already used by this project, with the "
            "experimental purpose and whether the expanded dataset reuses it."
        ),
        "n_questions": len(exposure["registry"]),
        "reuse_counts": dict(Counter(item["reuse"] for item in exposure["registry"].values())),
        "previously_reserved_unused": [],
        "questions": list(exposure["registry"].values()),
    }
    dump(root / outputs["registry"], registry_payload)
    manifest["files"] = {
        "train_sha256": sha256_file(root / outputs["train"]),
        "validation_sha256": sha256_file(root / outputs["validation"]),
        "fresh_test_sha256": sha256_file(root / outputs["fresh_test"]),
        "registry_sha256": sha256_file(root / outputs["registry"]),
    }
    dump(root / outputs["manifest"], manifest)


def assert_prototype_unchanged(root: Path) -> None:
    for relative, expected in PROTOTYPE_SHA256.items():
        actual = sha256_file(root / relative)
        if actual != expected:
            raise SystemExit(
                f"Prototype file {relative} changed. Expected sha256 {expected}, found {actual}."
            )


def max_cross_split_jaccard(records_by_split: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Highest token Jaccard between questions that sit in different splits."""
    prepared = {
        split: [(record["_id"], token_set(normalise_question(record["question"]))) for record in records]
        for split, records in records_by_split.items()
    }
    names = list(prepared)
    highest = 0.0
    pair: tuple[str, str, str, str] | None = None
    at_or_above_08 = 0
    at_or_above_threshold = 0
    threshold = 0.92
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1 :]:
            for left_id, left_tokens in prepared[left_name]:
                for right_id, right_tokens in prepared[right_name]:
                    score = jaccard(left_tokens, right_tokens)
                    if score >= 0.80:
                        at_or_above_08 += 1
                    if score >= threshold:
                        at_or_above_threshold += 1
                    if score > highest:
                        highest = score
                        pair = (left_name, left_id, right_name, right_id)
    return {
        "max_jaccard": highest,
        "pair": pair,
        "pairs_at_or_above_0_80": at_or_above_08,
        "pairs_at_or_above_0_92": at_or_above_threshold,
    }


def file_statistics(records: list[dict[str, Any]]) -> dict[str, Any]:
    support_counts = [len(record["supporting_facts"]) for record in records]
    context_counts = [len(record["context"]) for record in records]
    return {
        "n": len(records),
        "reused": sum(1 for record in records if record["reused"]),
        "newly_sampled": sum(1 for record in records if not record["reused"]),
        "type_counts": dict(Counter(str(record.get("type")) for record in records)),
        "level_counts": dict(Counter(str(record.get("level")) for record in records)),
        "partition_counts": dict(Counter(record["original_partition"] for record in records)),
        "avg_context_documents": sum(context_counts) / len(records),
        "avg_supporting_facts": sum(support_counts) / len(records),
    }


def support_problem_count(records: list[dict[str, Any]]) -> int:
    problems = 0
    for record in records:
        resolved = get_supporting_sentences(record)
        if len(resolved) != len(record["supporting_facts"]):
            problems += 1
    return problems


def normalised_overlap(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> list[tuple[str, str]]:
    right_by_text = {normalise_question(record["question"]): record["_id"] for record in right}
    hits = []
    for record in left:
        other = right_by_text.get(normalise_question(record["question"]))
        if other is not None:
            hits.append((record["_id"], other))
    return hits


def render_report(result: dict[str, Any]) -> str:
    checks = result["checks"]
    stats = result["stats"]
    manifest = result["manifest"]
    lines = [
        "# Dataset preparation and validation report",
        "",
        "Expanded HotpotQA distractor splits for the final study. Counts below were calculated from the written files and from the cached official source. They are not estimates.",
        "",
        "## 1. Existing dataset audit",
        "",
        "The saved 100-question prototype and the 200-question prototype files still match the hashes recorded before this step.",
        "",
        "| Dataset | Questions | Split | Official partition | Role in later experiments |",
        "|---|---:|---|---|---|",
        "| `data/hotpot_n100_seed42.gold.json` | 100 | 60 train / 20 validation / 20 test | validation | Prototype training, threshold selection, prototype test, Stream A comparison, Nano-JEV, qualitative review |",
        "| `data/hotpot_n200_seed42.gold.json` | 200 | 100 train / 40 validation / 60 test | validation | JEV controller training, JEV threshold selection, JEV test evaluation |",
        "",
        f"Previously exposed questions: **{stats['exposed_n']}**. Previously reserved but unused: **0**.",
        "",
        "The 60-question prototype test of the 200-question split is not an untouched test. `scripts/run_jev_evaluation.py` generated its trajectories and wrote controller metrics for it. The 20-question test inside the original 100 was later placed in the 200-question training split. Those 80 questions are quarantined rather than reused.",
        "",
        "## 2. Sampling methodology",
        "",
        manifest["sampling"],
        "",
        manifest["reuse_policy"],
        "",
        "Categories were not rebalanced. A simple random sample keeps the official training mix of bridge and comparison questions, and the official easy/medium/hard mix, in expectation. The fresh test keeps the official validation mix. The validation copy of this revision stores every question as level `hard`; that value is preserved and is not used as a real difficulty distribution.",
        "",
        f"Seed: `{manifest['seed']}`. Near-duplicate token Jaccard threshold: `{manifest['near_duplicate_jaccard']}`.",
        "",
        "## 3. Final dataset sizes",
        "",
        "| Split | Questions | Reused | Newly sampled |",
        "|---|---:|---:|---:|",
        f"| Training | {stats['train']['n']} | {stats['train']['reused']} | {stats['train']['newly_sampled']} |",
        f"| Validation | {stats['validation']['n']} | {stats['validation']['reused']} | {stats['validation']['newly_sampled']} |",
        f"| Fresh test | {stats['test']['n']} | {stats['test']['reused']} | {stats['test']['newly_sampled']} |",
        f"| Total | {stats['total_n']} | {stats['reused_n']} | {stats['newly_sampled_n']} |",
        "",
        "## 4. Original versus expanded dataset",
        "",
        "| | 100-question prototype | 200-question prototype | Expanded dataset |",
        "|---|---:|---:|---:|",
        "| Questions | 100 | 200 | "
        f"{stats['total_n']} |",
        "| Train / validation / test | 60 / 20 / 20 | 100 / 40 / 60 | "
        f"{stats['train']['n']} / {stats['validation']['n']} / {stats['test']['n']} |",
        "| Official partition of every question | validation | validation | "
        "new development from train; reused rows and fresh test from validation |",
        "| Questions reused from the prototypes | — | the original 100 became its training set | "
        f"{stats['reused_n']} non-test development questions |",
        "",
        "## 5. Question type and difficulty",
        "",
        "Official training population "
        f"({manifest['population']['train_rows']} questions): "
        f"types {manifest['population']['train_type_counts']}, "
        f"levels {manifest['population']['train_level_counts']}.",
        "",
        "Official validation population "
        f"({manifest['population']['validation_rows']} questions): "
        f"types {manifest['population']['validation_type_counts']}, "
        f"levels {manifest['population']['validation_level_counts']}.",
        "",
        "| Split | Bridge | Comparison | Easy | Medium | Hard | Avg context documents | Avg supporting facts |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("train", "validation", "test"):
        item = stats[name]
        types = item["type_counts"]
        levels = item["level_counts"]
        lines.append(
            f"| {name} | {types.get('bridge', 0)} | {types.get('comparison', 0)} | "
            f"{levels.get('easy', 0)} | {levels.get('medium', 0)} | {levels.get('hard', 0)} | "
            f"{item['avg_context_documents']:.3f} | {item['avg_supporting_facts']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## 6. Previously exposed question audit",
            "",
            f"Registry size: **{stats['exposed_n']}**.",
            f"Reused in training: **{stats['train']['reused']}**.",
            f"Reused in validation: **{stats['validation']['reused']}**.",
            f"Quarantined and not assigned to any new split: **{stats['quarantined_n']}**.",
            f"Previously exposed questions excluded from the fresh test: **{stats['exposed_n']}**.",
            "",
            "Artifact scan files: "
            f"{manifest['exposure']['artifact_scan_files']}. "
            f"Extra HotpotQA ids outside the registry: {len(manifest['exposure']['extra_real_ids'])}. "
            f"Id-shaped strings that are not HotpotQA ids: {manifest['exposure']['scan_noise_strings']}.",
            "",
            "## 7. Data leakage verification",
            "",
            f"Cross-split id overlap: **{stats['id_overlap']}**.",
            f"Cross-split exact normalised question overlap: **{stats['text_overlap']}**.",
            f"Previously exposed ids in the fresh test: **{stats['exposed_in_test']}**.",
            f"Quarantined ids in training or validation: **{stats['quarantined_in_development']}**.",
            f"Fresh-test overlap with Nano-JEV calibration or in-distribution test: **{stats['nano_in_test']}**.",
            f"New development questions that also fall in Nano-JEV's published 6,000-question training subset: **{manifest['exposure']['new_development_overlap_with_nano_jev_train']}**.",
            f"Highest cross-split token Jaccard: **{stats['near_duplicate']['max_jaccard']:.4f}**.",
            f"Cross-split pairs at or above 0.80: **{stats['near_duplicate']['pairs_at_or_above_0_80']}**.",
            f"Cross-split pairs at or above 0.92: **{stats['near_duplicate']['pairs_at_or_above_0_92']}**.",
            "",
            "TypeSafe JEV's pretraining questions cannot be listed from this repository. The fresh test is therefore not certified free of that external corpus.",
            "",
            "## 8. Dataset validation",
            "",
            "| Verification check | Expected result | Actual result | Status |",
            "|---|---|---|---|",
        ]
    )
    for check in checks:
        lines.append(
            f"| {check['name']} | {check['expected']} | {check['actual']} | {check['status']} |"
        )
    lines.extend(
        [
            "",
            f"Invalid or duplicate source rows are counted in the manifest under `population.train_drop_reasons` and `population.validation_drop_reasons`. Near-duplicate rejections during sampling: {manifest['rejections']['near_duplicate']}. Exact-text rejections during sampling: {manifest['rejections']['exact_normalised_text']}.",
            "",
            "## 9. Created or modified files",
            "",
            "- `src/dataset_expansion.py`",
            "- `src/data_loader.py` (sealed-path guard only)",
            "- `scripts/prepare_expanded_dataset.py`",
            "- `scripts/validate_expanded_dataset.py`",
            "- `tests/test_expanded_dataset.py`",
            "- `data/expanded/preparation_config.yaml`",
            "- `data/expanded/exposed_question_registry.json`",
            "- `data/expanded/split_manifest.json`",
            "- `data/expanded/train.json`",
            "- `data/expanded/validation.json`",
            "- `data/expanded/sealed/fresh_test.json`",
            "- `data/expanded/sealed/SEALED`",
            "- `reports/dataset_preparation_report.md`",
            "",
            "The original prototype files were not rewritten. Their sha256 values still match the pre-step record.",
            "",
            "## 10. Reproduction",
            "",
            "```bash",
            "python scripts/prepare_expanded_dataset.py --config data/expanded/preparation_config.yaml",
            "python scripts/validate_expanded_dataset.py --config data/expanded/preparation_config.yaml",
            "```",
            "",
            "Source: `hotpotqa/hotpot_qa`, subset `distractor`, revision "
            f"`{manifest['revision']}`. The preparation script reads the local Hugging Face arrow cache. Restore that cache with:",
            "",
            "```bash",
            "python -c \"from datasets import load_dataset; load_dataset('hotpotqa/hotpot_qa', 'distractor')\"",
            "```",
            "",
            f"Sampling seed `{manifest['seed']}` uses `random.Random.shuffle`. Nano-JEV's published split uses `numpy.random.default_rng(0).permutation`, the same permutation as `datasets.Dataset.shuffle(seed=0)`.",
            "",
            "## 11. Known limitations",
            "",
        ]
    )
    for item in manifest["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def validate_dataset(config_path: Path) -> dict[str, Any]:
    root = ROOT
    config = load_config(config_path)
    assert_prototype_unchanged(root)
    outputs = config["outputs"]
    train = load_gold_json(root / outputs["train"])
    validation = load_gold_json(root / outputs["validation"])
    try:
        load_gold_json(root / outputs["fresh_test"])
        sealed_refused = False
    except PermissionError:
        sealed_refused = True
    test = load_gold_json(root / outputs["fresh_test"], allow_sealed=True)
    manifest = read_json(root / outputs["manifest"])
    registry = read_json(root / outputs["registry"])

    arrow_dir = find_arrow_dir(config["dataset"]["revision"])
    id_order = full_id_order(arrow_dir)
    source = load_source(arrow_dir)
    source["train_ids_in_order"] = id_order["train"]
    source["validation_ids_in_order"] = id_order["validation"]
    exposure = build_exposure(root)
    selection = select_questions(source, exposure, config)

    stats = {
        "train": file_statistics(train),
        "validation": file_statistics(validation),
        "test": file_statistics(test),
    }
    stats["total_n"] = stats["train"]["n"] + stats["validation"]["n"] + stats["test"]["n"]
    stats["reused_n"] = stats["train"]["reused"] + stats["validation"]["reused"] + stats["test"]["reused"]
    stats["newly_sampled_n"] = stats["total_n"] - stats["reused_n"]
    stats["exposed_n"] = len(exposure["registry"])
    stats["quarantined_n"] = sum(1 for item in exposure["registry"].values() if item["reuse"] == "quarantined")
    train_ids = {record["_id"] for record in train}
    val_ids = {record["_id"] for record in validation}
    test_ids = {record["_id"] for record in test}
    stats["within_split_duplicate_ids"] = (
        (len(train) - len(train_ids))
        + (len(validation) - len(val_ids))
        + (len(test) - len(test_ids))
    )
    exposed_ids = set(exposure["registry"])
    quarantined_ids = {item["question_id"] for item in exposure["registry"].values() if item["reuse"] == "quarantined"}
    stats["id_overlap"] = len(train_ids & val_ids) + len(train_ids & test_ids) + len(val_ids & test_ids)
    stats["text_overlap"] = (
        len(normalised_overlap(train, validation))
        + len(normalised_overlap(train, test))
        + len(normalised_overlap(validation, test))
    )
    stats["exposed_in_test"] = len(test_ids & exposed_ids)
    stats["quarantined_in_development"] = len((train_ids | val_ids) & quarantined_ids)
    nano = nano_jev_ids(id_order["train"], id_order["validation"], config)
    stats["nano_in_test"] = len(test_ids & (nano["calibration"] | nano["indist_test"]))
    stats["support_problems"] = (
        support_problem_count(train) + support_problem_count(validation) + support_problem_count(test)
    )
    stats["missing_fields"] = _missing_field_count(train + validation + test)
    stats["near_duplicate"] = max_cross_split_jaccard(
        {"train": train, "validation": validation, "test": test}
    )
    stats["loader_train"] = len(train)
    stats["sealed_refused"] = sealed_refused
    stats["reproducible"] = (
        [record["_id"] for record in train] == selection["train_ids"]
        and [record["_id"] for record in validation] == selection["val_ids"]
        and [record["_id"] for record in test] == selection["test_ids"]
    )
    stats["prototype_preserved"] = True
    assert_prototype_unchanged(root)
    stats["registry_matches"] = [item["question_id"] for item in registry["questions"]] == [
        item["question_id"] for item in exposure["registry"].values()
    ]
    file_hashes = manifest.get("files", {})
    stats["file_hashes_match"] = (
        file_hashes.get("train_sha256") == sha256_file(root / outputs["train"])
        and file_hashes.get("validation_sha256") == sha256_file(root / outputs["validation"])
        and file_hashes.get("fresh_test_sha256") == sha256_file(root / outputs["fresh_test"])
    )

    expected_counts = config["counts"]
    checks = [
        _check("Duplicate ids within a split", 0, stats["within_split_duplicate_ids"]),
        _check("Written file hashes match the manifest", "Yes", "Yes" if stats["file_hashes_match"] else "No"),
        _check("Training questions", expected_counts["train"], stats["train"]["n"]),
        _check("Validation questions", expected_counts["validation"], stats["validation"]["n"]),
        _check("Fresh test questions", expected_counts["test"], stats["test"]["n"]),
        _check("Cross-split ID overlap", 0, stats["id_overlap"]),
        _check("Cross-split exact question duplication", 0, stats["text_overlap"]),
        _check("Previously exposed questions in fresh test", 0, stats["exposed_in_test"]),
        _check("Invalid supporting fact references", 0, stats["support_problems"]),
        _check("Reproducible sampling", "Yes", "Yes" if stats["reproducible"] else "No"),
        _check("Original prototype preserved", "Yes", "Yes" if stats["prototype_preserved"] else "No"),
        _check("Sealed test load refused", "Yes", "Yes" if sealed_refused else "No"),
        _check("Missing question, answer, or context", 0, stats["missing_fields"]),
        _check("Quarantined test questions in development", 0, stats["quarantined_in_development"]),
        _check("Nano-JEV calib/test ids in fresh test", 0, stats["nano_in_test"]),
        _check("Cross-split near-duplicates at Jaccard 0.92", 0, stats["near_duplicate"]["pairs_at_or_above_0_92"]),
        _check("Registry matches a fresh audit", "Yes", "Yes" if stats["registry_matches"] else "No"),
    ]
    failed = [check for check in checks if check["status"] != "PASS"]
    result = {
        "checks": checks,
        "stats": stats,
        "manifest": manifest,
        "failed": [check["name"] for check in failed],
    }
    report_path = root / outputs["report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(result), encoding="utf-8")
    print(f"Wrote {report_path.relative_to(root)}")
    for check in checks:
        print(f"  {check['status']:4}  {check['name']}: {check['actual']}")
    if failed:
        raise SystemExit(f"{len(failed)} validation checks failed.")
    print("Validation passed.")
    return result


def _missing_field_count(records: list[dict[str, Any]]) -> int:
    missing = 0
    for record in records:
        if not str(record.get("question", "")).strip():
            missing += 1
            continue
        if not str(record.get("answer", "")).strip():
            missing += 1
            continue
        if not record.get("context"):
            missing += 1
            continue
        if not record.get("supporting_facts"):
            missing += 1
    return missing


def _check(name: str, expected: Any, actual: Any) -> dict[str, Any]:
    return {
        "name": name,
        "expected": expected,
        "actual": actual,
        "status": "PASS" if actual == expected else "FAIL",
    }
