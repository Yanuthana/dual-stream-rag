"""Validate the Step 5 Stream B pilot outputs.

This script checks training-only scope, feature ordering, finite values,
prefix consistency already recorded by the pilot, and sealed-test exclusion.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, write_json
from src.stream_b_features import STREAM_B_FEATURE_NAMES, load_feature_config, output_root
from src.verifier_history import VERIFIER_HISTORY_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = load_feature_config()
    pilot = output_root(cfg) / "pilot"
    analysis = json.loads((pilot / "pilot_analysis.json").read_text(encoding="utf-8"))
    sample = json.loads((pilot / "sample_question_ids.json").read_text(encoding="utf-8"))
    rows = load_jsonl(pilot / "features.jsonl")
    errors = []

    if sample["split"] != "train":
        errors.append("pilot sample is not training-only")
    if analysis["validation_questions_used"] != 0:
        errors.append("validation questions were used")
    if analysis["sealed_fresh_test_loaded"]:
        errors.append("sealed fresh test was loaded")
    if analysis["controller_trained"]:
        errors.append("controller was trained")
    if len(sample["question_ids"]) != 50:
        errors.append("pilot does not contain 50 questions")
    if len(rows) != analysis["n_states"]:
        errors.append("feature row count does not match analysis")

    splits = {row["split"] for row in rows}
    if splits != {"train"}:
        errors.append(f"unexpected splits in features: {splits}")
    conditions = {row["condition"] for row in rows}
    if conditions != {"normal", "distractor", "ranking_degraded"}:
        errors.append(f"unexpected conditions: {conditions}")

    for row in rows:
        if list(row["stream_b"]) != STREAM_B_FEATURE_NAMES:
            errors.append("stream_b feature order mismatch")
            break
        if list(row["verifier_history"]) != VERIFIER_HISTORY_FEATURE_NAMES:
            errors.append("verifier_history feature order mismatch")
            break
        for family in ("stream_b", "verifier_history", "step_index"):
            for name, value in row[family].items():
                if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    errors.append(f"non-finite value {family}.{name}")
                    break

    if not analysis["determinism"]["passed"]:
        errors.append("determinism check failed")
    if not analysis["prefix_consistency"]["passed"]:
        errors.append("prefix consistency check failed")
    if analysis["first_step_errors"]:
        errors.append("first-step handling failed")
    if analysis["invalid_values"]["stream_b"]["missing"] or analysis["invalid_values"]["stream_b"]["nan"]:
        errors.append("invalid Stream B values")

    payload = {
        "passed": not errors,
        "errors": errors,
        "n_feature_rows": len(rows),
        "n_questions": len(sample["question_ids"]),
        "split": "train",
        "validation_questions_used": 0,
        "sealed_fresh_test_loaded": False,
    }
    write_json(pilot / "pilot_validation.json", payload)
    print(json.dumps(payload, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
