"""Analyse cached Stream A JEV scores on the development splits.

Usage:
    python scripts/analyze_jev_scores.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "outputs" / "expanded" / "jev_scores" / ".mplconfig"))

from src.jev_score_analysis import analyse
from src.jev_score_generation import load_score_config


def main() -> None:
    cfg = load_score_config()
    summary = analyse(cfg)
    print(json.dumps({"n_joined_success_states": summary["n_joined_success_states"], "plots": summary["plots"]}, indent=2))


if __name__ == "__main__":
    main()
