"""Confirm the Step 7.2 evidence-first review artifacts.

The narrative report is stored at reports/step7_2_evidence_first_review.md.
This script checks that the analysis outputs exist and that the frozen
Step 7.1 controller was not overwritten.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    report = ROOT / "reports" / "step7_2_evidence_first_review.md"
    summary = ROOT / "outputs" / "expanded" / "step7_2_evidence_first" / "results" / "step7_2_summary.json"
    recommendation = ROOT / "outputs" / "expanded" / "step7_2_evidence_first" / "results" / "recommendation.json"
    frozen = ROOT / "outputs" / "expanded" / "final_controller" / "final_controller_config.json"
    missing = [str(path) for path in (report, summary, recommendation, frozen) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Step 7.2 artifacts: {missing}")
    frozen_cfg = json.loads(frozen.read_text(encoding="utf-8"))
    rec = json.loads(recommendation.read_text(encoding="utf-8"))
    if not frozen_cfg.get("frozen"):
        raise RuntimeError("Frozen controller config is no longer marked frozen.")
    if frozen_cfg["policies"]["proposed_dual_stream"]["controller_id"] != "rule_adaptive_dual_0.70_bump_0.10":
        raise RuntimeError("Frozen proposed controller was overwritten.")
    if rec.get("activated"):
        raise RuntimeError("Step 7.2 recommendation must remain unactivated.")
    print(f"report: {report.relative_to(ROOT)}")
    print(f"scenario: {rec['scenario']} ({rec['scenario_name']})")
    print("frozen controller preserved")
    print("recommendation not activated")


if __name__ == "__main__":
    main()
