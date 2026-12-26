"""Generate development retrieval trajectories for the expanded HotpotQA splits.

Usage:
    python scripts/generate_development_trajectories.py --pilot
    python scripts/generate_development_trajectories.py --split train
    python scripts/generate_development_trajectories.py --split validation
    python scripts/generate_development_trajectories.py --all
    python scripts/generate_development_trajectories.py --all --force
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import (
    CONDITIONS,
    config_fingerprint,
    generate_split_condition,
    load_config,
    load_development_records,
    resolve_path,
    select_pilot_records,
    sha256_file,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate expanded-dataset development retrieval trajectories."
    )
    parser.add_argument("--config", default="data/expanded/trajectory_config.yaml")
    parser.add_argument("--pilot", action="store_true", help="Generate the 20-question training pilot.")
    parser.add_argument("--split", choices=["train", "validation"])
    parser.add_argument("--all", action="store_true", help="Generate train and validation trajectories.")
    parser.add_argument("--condition", choices=list(CONDITIONS))
    parser.add_argument("--force", action="store_true", help="Overwrite existing trajectory files.")
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    records = load_development_records(cfg)
    conditions = [args.condition] if args.condition else list(cfg["conditions"])
    resume = not (args.force or args.no_resume)

    jobs: list[tuple[str, list]] = []
    if args.pilot:
        pilot_cfg = cfg["pilot"]
        jobs.append(
            (
                "train",
                select_pilot_records(
                    records["train"],
                    n_bridge=int(pilot_cfg["n_bridge"]),
                    n_comparison=int(pilot_cfg["n_comparison"]),
                ),
            )
        )
    elif args.all:
        jobs.append(("train", records["train"]))
        jobs.append(("validation", records["validation"]))
    elif args.split:
        jobs.append((args.split, records[args.split]))
    else:
        raise SystemExit("Specify --pilot, --split, or --all.")

    started = time.perf_counter()
    summaries = []
    for split, split_records in jobs:
        pool = records[split]
        for condition in conditions:
            print(f"\n=== {split} / {condition} / {len(split_records)} questions ===")
            summary = generate_split_condition(
                split_records,
                split=split,
                condition=condition,
                pool_records=pool,
                cfg=cfg,
                resume=resume,
            )
            summaries.append(summary)
            print(
                f"generated_now={summary['generated_now']} "
                f"already_present={summary['already_present']} "
                f"failures={summary['failures']} "
                f"elapsed_sec={summary['elapsed_sec']:.2f}"
            )

    manifest = {
        "retrieval_config_id": cfg["retrieval_config_id"],
        "config_path": cfg["_config_path"],
        "config_sha256": cfg["_config_sha256"],
        "config_fingerprint": config_fingerprint(cfg),
        "pilot": bool(args.pilot),
        "force": bool(args.force),
        "elapsed_sec": time.perf_counter() - started,
        "jobs": summaries,
        "inputs": {
            "train_json": str(resolve_path(cfg["data"]["train_json"])),
            "validation_json": str(resolve_path(cfg["data"]["validation_json"])),
            "train_sha256": sha256_file(resolve_path(cfg["data"]["train_json"])),
            "validation_sha256": sha256_file(resolve_path(cfg["data"]["validation_json"])),
            "split_manifest": str(resolve_path(cfg["data"]["split_manifest"])),
        },
        "sealed_fresh_test_loaded": False,
        "prototype_reuse": False,
        "notes": [
            "Prototype trajectory caches were not reused.",
            "The sealed fresh-test file was not opened.",
            "The stopping controller was not consulted.",
        ],
    }
    manifest_name = "pilot_manifest.json" if args.pilot else "generation_manifest.json"
    manifest_path = resolve_path(cfg["outputs"]["root"]) / manifest_name
    write_json(manifest_path, manifest)
    print(f"\nWrote {manifest_path}")


if __name__ == "__main__":
    main()
