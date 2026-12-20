"""Check the expanded HotpotQA splits and write the preparation report.

This script re-runs the sampler and compares question ids. It does not score
the fresh test, and it does not train a controller.

Usage:
    python scripts/validate_expanded_dataset.py --config data/expanded/preparation_config.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_expansion import validate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the expanded HotpotQA splits.")
    parser.add_argument("--config", default="data/expanded/preparation_config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).resolve().parents[1] / config_path
    validate_dataset(config_path)


if __name__ == "__main__":
    main()
