"""Limited Step 4 audit for the JEV cache-index race and diagnostic definitions.

This script reads score metadata and source code. It does not regenerate JEV
scores, modify Stream A, or use validation questions for feature development.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, write_json
from src.jev_score_generation import CONDITIONS, SPLITS, load_score_config, output_root, score_paths
from src.stream_b_features import load_feature_config, output_root as stream_b_root

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    score_cfg = load_score_config()
    feature_cfg = load_feature_config()
    hashes: dict[str, list[dict[str, str]]] = defaultdict(list)
    sources = Counter()
    n_states = 0
    n_success = 0
    for split in SPLITS:
        for condition in CONDITIONS:
            path = score_paths(score_cfg, split, condition)["scores"]
            for row in load_jsonl(path):
                n_states += 1
                if row.get("status") == "success":
                    n_success += 1
                digest = row.get("input_hash")
                hashes[digest].append(
                    {
                        "split": split,
                        "condition": condition,
                        "source": str(row.get("source")),
                    }
                )
                sources[str(row.get("source"))] += 1

    unique_inputs = len(hashes)
    duplicate_input_states = n_states - unique_inputs
    extra_states_in_duplicate_groups = sum(len(rows) - 1 for rows in hashes.values() if len(rows) > 1)

    generation = json.loads((output_root(score_cfg) / "full_generation.json").read_text(encoding="utf-8"))
    reported_reuse = generation["stats"]["identical_input_reuse_states"]

    source_text = (ROOT / "src" / "jev_score_generation.py").read_text(encoding="utf-8")
    cache_fix = {
        "lock_present": "self._lock = threading.Lock()" in source_text,
        "write_index_copies_under_lock": "records = list(self.records.values())" in source_text,
        "lookup_uses_lock": "def lookup_inference" in source_text and "with self._lock:" in source_text,
        "append_uses_lock": "def append_inference" in source_text,
    }

    analysis = json.loads((output_root(score_cfg) / "analysis.json").read_text(encoding="utf-8"))
    payload = {
        "n_state_records": n_states,
        "n_success": n_success,
        "unique_input_hashes": unique_inputs,
        "duplicate_input_states_from_totals": duplicate_input_states,
        "extra_states_in_duplicate_groups": extra_states_in_duplicate_groups,
        "reported_identical_input_reuse_states": reported_reuse,
        "difference_duplicate_minus_reported_reuse": duplicate_input_states - reported_reuse,
        "state_sources": dict(sources),
        "cache_index_fix": cache_fix,
        "diagnostic_definitions": {
            "high_score_insufficient": "state is not sufficient under supporting-fact coverage and JEV score >= 0.70",
            "low_score_sufficient": "state is sufficient and JEV score <= 0.30",
            "score_increase_without_new_support": "consecutive states where coverage does not increase and score rises by at least 0.15",
            "high_score_while_coverage_stagnant": "consecutive states where current score >= 0.70, coverage does not increase, and current state is insufficient",
            "incomplete_multihop": "final trajectory state is insufficient, score >= 0.70, and coverage > 0",
            "distractor_inflation": "final distractor state is insufficient and its score exceeds the matched normal final score by at least 0.20",
            "score_fluctuations": "consecutive states whose absolute score change is at least 0.25",
            "counts_from_analysis_json": analysis.get("failures", {}).get("counts"),
        },
        "scores_regenerated": False,
        "stream_a_modified": False,
    }
    out = stream_b_root(feature_cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "step4_cache_audit.json", payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
