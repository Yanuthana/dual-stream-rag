"""Prepare the expanded HotpotQA training, validation, and fresh-test splits.

The original prototype files are read and then checked. They are not rewritten.

Usage:
    python scripts/prepare_expanded_dataset.py --config data/expanded/preparation_config.yaml
    python scripts/prepare_expanded_dataset.py --config data/expanded/preparation_config.yaml --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_expansion import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare the expanded HotpotQA splits.")
    parser.add_argument("--config", default="data/expanded/preparation_config.yaml")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the expanded splits even if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).resolve().parents[1] / config_path
    prepare_dataset(config_path, force=args.force)


if __name__ == "__main__":
    main()
