"""Generate and cache Stream A JEV scores for development retrieval states.

Usage:
    python scripts/generate_jev_scores.py --pilot
    python scripts/generate_jev_scores.py --all
    python scripts/generate_jev_scores.py --pilot --interrupt-after 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import write_json
from src.jev_score_generation import (
    CONDITIONS,
    SPLITS,
    assert_development_only,
    load_development_question_ids,
    load_env_api_key,
    load_pilot_question_ids,
    load_score_config,
    output_root,
    score_states,
    verify_preservation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate cached JEV scores.")
    parser.add_argument("--config", default="data/expanded/jev_score_config.yaml")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--interrupt-after", type=int, default=None)
    parser.add_argument("--split", choices=["train", "validation"])
    parser.add_argument("--condition", choices=list(CONDITIONS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_score_config(args.config)
    assert_development_only(cfg)
    load_development_question_ids(cfg)
    load_env_api_key()

    jobs = []
    question_ids = None
    if args.pilot:
        question_ids = set(load_pilot_question_ids(cfg))
        splits = ["train"]
    elif args.all:
        splits = list(SPLITS)
    elif args.split:
        splits = [args.split]
    else:
        raise SystemExit("Specify --pilot, --all, or --split.")

    conditions = [args.condition] if args.condition else list(CONDITIONS)
    for split in splits:
        for condition in conditions:
            jobs.append((split, condition, question_ids))

    stats = score_states(
        cfg,
        jobs,
        interrupt_after=args.interrupt_after,
        progress=lambda message: print(message, flush=True),
    )
    preservation = verify_preservation(cfg)
    payload = {
        "mode": "pilot" if args.pilot else "full" if args.all else "partial",
        "jobs": [
            {"split": split, "condition": condition, "n_question_ids": None if ids is None else len(ids)}
            for split, condition, ids in jobs
        ],
        "stats": stats,
        "preservation_failures": [row for row in preservation if row["status"] != "PASS"],
        "score_config_id": cfg["score_config_id"],
        "model": cfg["stream_a"]["model"],
    }
    name = "pilot_generation.json" if args.pilot else "full_generation.json"
    if args.interrupt_after is not None:
        name = "interrupted_generation.json"
    write_json(output_root(cfg) / name, payload)
    print(json.dumps(payload, indent=2))
    if stats["failed"] or payload["preservation_failures"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
