"""prepare_data.py — Build the 200-question HotpotQA prototype and write splits.

Usage:
    python scripts/prepare_data.py [--config config.yaml] [--debug] [--force]

Full mode writes:
  data/hotpot_n200_seed42.gold.json
  data/splits.json

Split (question-level, no shared ids):
  train  100  the existing seed-42 development sample
  val     40  held-out questions, used to choose score thresholds
  test    60  held-out questions, used to measure final performance

The extra 100 questions are drawn with random.Random(seed).sample from the
official HotpotQA development distractor split, after dropping the 100
development ids. The first 40 of that draw are validation and the remaining
60 are test. Re-running without --force leaves an existing 200-question file
and splits.json unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

# Allow running from the project root without installing the package.
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

from src.data_loader import (
    HotpotRecord,
    build_splits,
    get_supporting_sentences,
    load_gold_json,
    save_splits,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare the 200-question HotpotQA prototype.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the 200-question file and overwrite splits.json.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Override config mode to debug (20 questions, fraction split).",
    )
    return p.parse_args()


def _as_gold_row(raw: dict[str, Any]) -> HotpotRecord:
    supporting = raw["supporting_facts"]
    context = raw["context"]
    titles = list(supporting["title"])
    sent_ids = [int(x) for x in supporting["sent_id"]]
    ctx_titles = list(context["title"])
    ctx_sentences = [
        [str(sentence) for sentence in sentences]
        for sentences in context["sentences"]
    ]
    return {
        "_id": str(raw["id"]),
        "question": str(raw["question"]),
        "answer": str(raw["answer"]),
        "type": raw.get("type"),
        "level": raw.get("level"),
        "supporting_facts": [[title, sid] for title, sid in zip(titles, sent_ids)],
        "context": [[title, sentences] for title, sentences in zip(ctx_titles, ctx_sentences)],
    }


def _support_resolves(row: HotpotRecord) -> bool:
    context = {title: sentences for title, sentences in row["context"]}
    if len(row["supporting_facts"]) < 2 or not str(row["question"]).strip():
        return False
    for title, sent_id in row["supporting_facts"]:
        sentences = context.get(title)
        if sentences is None or sent_id < 0 or sent_id >= len(sentences):
            return False
    return True


def load_eligible_dev_rows(parquet_path: Path) -> list[HotpotRecord]:
    """Read the official development distractor split and keep resolvable questions.

    Row order matches the parquet, which is the same order used to draw the
    original 100-question development sample.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise SystemExit(
            "DuckDB is required to draw the extra HotpotQA questions.\n"
            "Install it with: pip install duckdb"
        ) from exc

    if not parquet_path.is_file():
        raise SystemExit(f"HotpotQA parquet not found at {parquet_path}")

    connection = duckdb.connect()
    table = connection.execute(
        "SELECT id, question, answer, type, level, supporting_facts, context "
        "FROM read_parquet(?)",
        [str(parquet_path)],
    ).fetchall()
    columns = ["id", "question", "answer", "type", "level", "supporting_facts", "context"]

    eligible: list[HotpotRecord] = []
    seen: set[str] = set()
    for raw_row in table:
        row = _as_gold_row(dict(zip(columns, raw_row)))
        if row["_id"] in seen or not _support_resolves(row):
            continue
        seen.add(row["_id"])
        eligible.append(row)
    return eligible


def draw_held_out(
    development: list[HotpotRecord],
    eligible: list[HotpotRecord],
    n_val: int,
    n_test: int,
    seed: int,
) -> tuple[list[HotpotRecord], list[HotpotRecord]]:
    """Draw validation and test questions from rows outside the development set."""
    development_ids = {row["_id"] for row in development}
    missing = development_ids.difference(row["_id"] for row in eligible)
    if missing:
        raise SystemExit(
            f"{len(missing)} development questions are not in the HotpotQA "
            "development distractor split."
        )

    pool = [row for row in eligible if row["_id"] not in development_ids]
    need = n_val + n_test
    if len(pool) < need:
        raise SystemExit(f"Only {len(pool)} held-out questions; need {need}.")

    drawn = random.Random(seed).sample(pool, need)
    return drawn[:n_val], drawn[n_val:]


def _count_types(records: list[HotpotRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        key = str(record.get("type"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def write_manifest(
    path: Path,
    train: list[HotpotRecord],
    val: list[HotpotRecord],
    test: list[HotpotRecord],
    seed: int,
    parquet_path: Path,
) -> None:
    payload = {
        "population": "hotpotqa/hotpot_qa distractor validation (official development set)",
        "seed": seed,
        "sampling": (
            "train is the existing seed-42 100-question development file, in its "
            "original order. val and test are random.Random(seed).sample of the "
            "remaining eligible development questions; the first val_n rows of "
            "that draw are validation and the rest are test."
        ),
        "counts": {"train": len(train), "val": len(val), "test": len(test)},
        "type_counts": {
            "train": _count_types(train),
            "val": _count_types(val),
            "test": _count_types(test),
        },
        "parquet": str(parquet_path),
        "question_ids": {
            "train": [row["_id"] for row in train],
            "val": [row["_id"] for row in val],
            "test": [row["_id"] for row in test],
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Selection manifest written to {path}")


def prepare_prototype(cfg: dict[str, Any], root: Path, force: bool) -> None:
    data_cfg = cfg["data"]
    split_cfg = cfg["splits"]
    train_n = int(split_cfg["train_n"])
    val_n = int(split_cfg["val_n"])
    test_n = int(split_cfg["test_n"])
    seed = int(split_cfg["seed"])
    full_n = int(data_cfg["full_n"])
    if train_n + val_n + test_n != full_n:
        raise SystemExit(
            f"Split counts {train_n}+{val_n}+{test_n} do not equal full_n {full_n}."
        )

    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    gold_path = root / data_cfg["gold_json"]
    dev_path = root / data_cfg["development_json"]
    splits_path = root / data_cfg["splits_file"]
    manifest_path = gold_path.with_suffix(".manifest.json")

    if gold_path.exists() and splits_path.exists() and not force:
        records = load_gold_json(gold_path)
        with splits_path.open(encoding="utf-8") as fh:
            existing = json.load(fh)
        print(f"Prototype already present at {gold_path} ({len(records)} questions).")
        print(
            f"Existing splits — train: {len(existing['train'])}  "
            f"val: {len(existing['val'])}  test: {len(existing['test'])}"
        )
        print("Use --force to redraw the held-out questions and overwrite splits.")
        return

    development = load_gold_json(dev_path)
    if len(development) != train_n:
        raise SystemExit(
            f"Development file {dev_path} has {len(development)} questions; "
            f"train_n is {train_n}."
        )

    parquet_path = Path(data_cfg["hotpot_parquet"])
    if not parquet_path.is_absolute():
        parquet_path = root / parquet_path

    print(f"Reading HotpotQA development split from {parquet_path}")
    eligible = load_eligible_dev_rows(parquet_path)
    print(f"Eligible development questions: {len(eligible)}")

    val_records, test_records = draw_held_out(
        development, eligible, val_n, test_n, seed
    )
    prototype = development + val_records + test_records
    if len(prototype) != full_n:
        raise SystemExit(f"Built {len(prototype)} questions; expected {full_n}.")
    if len({row["_id"] for row in prototype}) != full_n:
        raise SystemExit("Prototype question ids are not unique.")

    gold_path.write_text(
        json.dumps(prototype, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {len(prototype)} questions to {gold_path}")

    splits = {
        "train": development,
        "val": val_records,
        "test": test_records,
    }
    save_splits(splits, splits_path)
    write_manifest(manifest_path, development, val_records, test_records, seed, parquet_path)
    _report_resolution(prototype)


def prepare_debug(cfg: dict[str, Any], root: Path, force: bool) -> None:
    """Keep a small fraction split for the 20-question debug path."""
    gold_path = root / cfg["data"]["gold_json"]
    if not gold_path.exists():
        prepare_prototype(cfg, root, force=force)
    records = load_gold_json(gold_path)
    n = int(cfg["data"]["debug_n"])
    splits_path = root / cfg["data"]["splits_file"]
    if splits_path.exists() and not force:
        print(f"Splits file already exists at {splits_path}. Use --force to overwrite.")
        return
    splits = build_splits(records, train_frac=0.60, val_frac=0.20, seed=cfg["splits"]["seed"], n=n)
    save_splits(splits, splits_path)
    print(
        f"Debug splits — train: {len(splits['train'])}  "
        f"val: {len(splits['val'])}  test: {len(splits['test'])}"
    )


def _report_resolution(records: list[HotpotRecord]) -> None:
    problems = 0
    for record in records:
        resolved = get_supporting_sentences(record)
        if len(resolved) != len(record["supporting_facts"]):
            problems += 1
            print(f"  WARNING: unresolved supporting facts for {record['_id']}")
    if problems == 0:
        print(f"Supporting-fact resolution OK for all {len(records)} questions.")
    else:
        print(f"WARNING: {problems} questions had unresolvable supporting facts.")


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).parent.parent / config_path
    root = config_path.parent

    with config_path.open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    mode = "debug" if args.debug else cfg.get("mode", "full")
    if mode == "debug":
        prepare_debug(cfg, root, force=args.force)
    else:
        prepare_prototype(cfg, root, force=args.force)

    print(f"\nMode: {mode}")
    print("Data preparation complete.  Next step:")
    print("  python scripts/generate_trajectories.py --config config.yaml")


if __name__ == "__main__":
    main()
