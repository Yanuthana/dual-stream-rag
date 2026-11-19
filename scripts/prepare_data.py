"""prepare_data.py — Copy gold JSON to data/ and write question-level splits.

Usage:
    python scripts/prepare_data.py [--config config.yaml] [--debug]

This script must be run before any other script.  It:
1. Copies hotpot_n100_seed42.gold.json into data/
2. Writes data/splits.json with train / val / test question IDs
3. Prints a summary so you can sanity-check the numbers

The splits are written once.  Re-running the script is safe — it will not
overwrite splits.json if it already exists unless --force is passed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# Allow running from the project root without installing the package.
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

from src.data_loader import (
    build_splits,
    get_supporting_sentences,
    load_gold_json,
    save_splits,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare data and splits for the PoC.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing splits.json if it already exists.",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="Override config mode to debug (20 questions).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).parent.parent / config_path

    with config_path.open() as fh:
        cfg = yaml.safe_load(fh)

    mode = "debug" if args.debug else cfg.get("mode", "full")
    n = cfg["data"]["debug_n"] if mode == "debug" else cfg["data"]["full_n"]

    # --- 1. Locate gold JSON ---
    gold_src = Path(cfg["data"]["gold_json"])
    if not gold_src.is_absolute():
        gold_src = config_path.parent / gold_src

    if not gold_src.exists():
        sys.exit(
            f"ERROR: Gold JSON not found at {gold_src}\n"
            "Place hotpot_n100_seed42.gold.json at data/hotpot_n100_seed42.gold.json."
        )

    # --- 2. Copy into data/ ---
    data_dir = config_path.parent / "data"
    data_dir.mkdir(exist_ok=True)
    gold_dst = data_dir / "hotpot_n100_seed42.gold.json"

    if not gold_dst.exists():
        shutil.copy2(gold_src, gold_dst)
        print(f"Copied gold JSON -> {gold_dst}")
    else:
        print(f"Gold JSON already present at {gold_dst} (not overwritten).")

    # --- 3. Load and validate ---
    records = load_gold_json(gold_dst)
    print(f"\nLoaded {len(records)} records from gold JSON.")

    # Validate supporting-fact resolution for the selected n records
    n_problems = 0
    for rec in records[:n]:
        sf_sents = get_supporting_sentences(rec)
        expected = len(rec["supporting_facts"])
        if len(sf_sents) != expected:
            print(
                f"  WARNING: question {rec['_id']} has {expected} supporting facts "
                f"but only {len(sf_sents)} could be resolved."
            )
            n_problems += 1

    if n_problems == 0:
        print(f"Supporting-fact resolution OK for all {n} selected questions.")
    else:
        print(f"WARNING: {n_problems} questions had unresolvable supporting facts.")

    # --- 4. Write splits ---
    splits_path = data_dir / "splits.json"

    if splits_path.exists() and not args.force:
        print(f"\nSplits file already exists at {splits_path}. Use --force to overwrite.")
        with splits_path.open() as fh:
            existing = json.load(fh)
        print(
            f"Existing splits — train: {len(existing['train'])}  "
            f"val: {len(existing['val'])}  test: {len(existing['test'])}"
        )
    else:
        splits = build_splits(
            records,
            train_frac=cfg["splits"]["train_frac"],
            val_frac=cfg["splits"]["val_frac"],
            seed=cfg["splits"]["seed"],
            n=n,
        )
        save_splits(splits, splits_path)
        print(
            f"\nSplits written — train: {len(splits['train'])}  "
            f"val: {len(splits['val'])}  test: {len(splits['test'])}"
        )

    # --- 5. Summary ---
    print(f"\nMode: {mode}  (using first {n} questions)")
    print("Data preparation complete.  Next step:")
    print("  python scripts/generate_trajectories.py --config config.yaml")


if __name__ == "__main__":
    main()
