"""data_loader.py — Load and partition HotpotQA questions from the pre-sampled gold JSON.

The prototype gold JSON is:
  data/hotpot_n200_seed42.gold.json

The first 100 records are the original seed-42 development sample
(data/hotpot_n100_seed42.gold.json). The next 40 are validation and the
last 60 are test. scripts/prepare_data.py writes that file.

Each record contains:
  _id, question, answer, type, level, supporting_facts, context

supporting_facts is a list of [title, sentence_index] pairs.
context is a list of [title, [sentence_0, sentence_1, ...]] pairs.

This module never downloads or re-generates the dataset.  If the file is
missing it raises a clear FileNotFoundError instead of silently substituting
fabricated data.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Type alias for a single HotpotQA record
# ---------------------------------------------------------------------------
HotpotRecord = dict[str, Any]


def _is_sealed_dataset(path: Path) -> bool:
    """True when a path is under a directory named ``sealed``.

    The expanded fresh-test split lives in ``data/expanded/sealed/``.
    Development scripts must not load it while features, thresholds, or
    controllers are still being chosen.
    """
    return "sealed" in path.parts


def load_gold_json(path: str | Path, *, allow_sealed: bool = False) -> list[HotpotRecord]:
    """Load the pre-sampled HotpotQA gold JSON.

    Args:
        path: Absolute or relative path to the HotpotQA gold JSON.
        allow_sealed: Required to read a file under a ``sealed`` directory.
            Leave this false during development.

    Returns:
        List of dicts, one per question.  Order is preserved (seed-42 order).

    Raises:
        FileNotFoundError: if the file does not exist.
        PermissionError: if the path is the sealed fresh-test split and
            ``allow_sealed`` is false.
        ValueError: if the file is empty or not a valid JSON list.
    """
    path = Path(path).resolve()
    if _is_sealed_dataset(path) and not allow_sealed:
        raise PermissionError(
            f"Refusing to load the sealed held-out dataset at {path}. "
            "Fresh-test questions are not available to development scripts. "
            "Pass allow_sealed=True only for a final, pre-registered evaluation."
        )
    if not path.exists():
        raise FileNotFoundError(
            f"Gold JSON not found at {path}.\n"
            "Run scripts/prepare_data.py to build data/hotpot_n200_seed42.gold.json."
        )

    with path.open("r", encoding="utf-8") as fh:
        records = json.load(fh)

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(f"Expected a non-empty JSON list in {path}.")

    return records


def get_context_map(record: HotpotRecord) -> dict[str, list[str]]:
    """Return a mapping from passage title to list of sentences.

    Args:
        record: A single HotpotQA record.

    Returns:
        {title: [sentence_0, sentence_1, ...]}
    """
    return {title: sentences for title, sentences in record["context"]}


def get_supporting_sentences(record: HotpotRecord) -> list[tuple[str, int, str]]:
    """Return annotated supporting sentences as (title, sent_idx, text) triples.

    Args:
        record: A single HotpotQA record.

    Returns:
        List of (title, sentence_index, sentence_text) for every supporting fact.
        If a [title, sent_idx] pair cannot be resolved in context, it is skipped
        and a warning is printed (should not happen for the validated 100-question
        sample).
    """
    context_map = get_context_map(record)
    result: list[tuple[str, int, str]] = []

    for title, sent_idx in record["supporting_facts"]:
        sentences = context_map.get(title)
        if sentences is None:
            print(f"WARNING: supporting fact title '{title}' not in context for "
                  f"question {record['_id']}")
            continue
        if sent_idx >= len(sentences):
            print(f"WARNING: supporting fact sent_idx {sent_idx} out of range for "
                  f"title '{title}' (len={len(sentences)}) in question {record['_id']}")
            continue
        result.append((title, sent_idx, sentences[sent_idx]))

    return result


def build_splits(
    records: list[HotpotRecord],
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    seed: int = 42,
    n: int | None = None,
) -> dict[str, list[HotpotRecord]]:
    """Partition records into train / val / test splits at the question level.

    All retrieval steps from a single question go to the same split.  This
    prevents the classifier from memorising question-specific patterns.

    Args:
        records: Full list of HotpotQA records (preserves order before shuffle).
        train_frac: Fraction for training (e.g. 0.60).
        val_frac: Fraction for validation (e.g. 0.20).
        seed: Random seed for reproducibility.
        n: If given, use only the first n records (for debug mode).

    Returns:
        {"train": [...], "val": [...], "test": [...]}
    """
    if n is not None:
        records = records[:n]

    indices = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_total = len(indices)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)

    train_idx = set(indices[:n_train])
    val_idx = set(indices[n_train: n_train + n_val])

    train = [records[i] for i in range(n_total) if i in train_idx]
    val = [records[i] for i in range(n_total) if i in val_idx]
    test = [records[i] for i in range(n_total) if i not in train_idx and i not in val_idx]

    return {"train": train, "val": val, "test": test}


def save_splits(splits: dict[str, list[HotpotRecord]], out_path: str | Path) -> None:
    """Persist split assignments to a JSON file.

    The file stores only question IDs (not full records) to keep it small.

    Args:
        splits: Output of build_splits().
        out_path: Path to write splits.json.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        split: [r["_id"] for r in recs]
        for split, recs in splits.items()
    }
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    print(f"Splits saved to {out_path}")


def load_splits(splits_path: str | Path) -> dict[str, list[str]]:
    """Load question IDs from a previously saved splits.json.

    Returns:
        {"train": [id, ...], "val": [id, ...], "test": [id, ...]}
    """
    splits_path = Path(splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Splits file not found at {splits_path}.  "
            "Run scripts/prepare_data.py first."
        )
    with splits_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def filter_by_split(
    records: list[HotpotRecord],
    splits: dict[str, list[str]],
    split_name: str,
) -> list[HotpotRecord]:
    """Return only the records belonging to a given split.

    Args:
        records: Full record list.
        splits: Output of load_splits().
        split_name: "train", "val", or "test".
    """
    allowed_ids = set(splits[split_name])
    return [r for r in records if r["_id"] in allowed_ids]


# ---------------------------------------------------------------------------
# Quick smoke test (run as __main__)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from pathlib import Path

    gold_path = Path(__file__).parent.parent / "data" / "hotpot_n200_seed42.gold.json"
    print(f"Loading from {gold_path}")
    records = load_gold_json(gold_path)
    print(f"Loaded {len(records)} records.")

    splits = build_splits(records, n=None)
    print(f"Train: {len(splits['train'])}  Val: {len(splits['val'])}  Test: {len(splits['test'])}")

    # Inspect first 3 questions
    for rec in records[:3]:
        print("\n" + "=" * 60)
        print(f"ID:       {rec['_id']}")
        print(f"Question: {rec['question']}")
        print(f"Answer:   {rec['answer']}")
        print(f"Type:     {rec['type']}")
        print(f"Supporting facts ({len(rec['supporting_facts'])}):")
        for sf_title, sf_idx in rec["supporting_facts"]:
            ctx = get_context_map(rec)
            sent = ctx.get(sf_title, [])
            text = sent[sf_idx] if sf_idx < len(sent) else "<MISSING>"
            print(f"  [{sf_title}][{sf_idx}] {text[:80]}...")
        print(f"Context passages: {[t for t, _ in rec['context']]}")
