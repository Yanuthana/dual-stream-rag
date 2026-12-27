"""Correct and freeze the Step 7.1 controller selection from saved results.

The first automated freeze treated a premature-stop reduction obtained with
extra retrieval as a Stream B improvement. Matched-cost evaluation showed that
this was an implementation defect in the selection logic. This script does not
retrain models or inspect the sealed test. It re-applies the frozen scientific
criteria to the saved Step 7.1 evidence and writes the corrected freeze.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.controller_dataset import load_development_tables
from src.controller_diagnostics import replay_with_policy, summarise_enriched
from src.controller_eval import replay_frame
from src.controller_features import SELECTED_STREAM_B_FEATURES, load_step7_1_config
from src.controller_inference import predict_stop
from src.controller_model import FittedController
from src.controller_operating_points import fast_question_grouped_bootstrap_delta
from src.controller_rules import make_rule_controller
from src.controller_dataset import matrix_from_frame
from src.development_trajectories import write_json
from src.controller_diagnostics import enrich_replay


def main() -> None:
    cfg = load_step7_1_config()
    summary_path = ROOT / "outputs/expanded/step7_1_controller/results/step7_1_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tables = load_development_tables(cfg)
    validation = tables["validation"]
    max_loops = int(cfg["retrieval"]["max_loops"])

    lr_a = FittedController.load(ROOT / "outputs/expanded/step7_1_controller/models/LR-A")
    lr_a.threshold = 0.64
    lr_probs = lr_a.predict_matrix(matrix_from_frame(validation, lr_a.feature_names))
    lr_replay = enrich_replay(replay_frame(validation, lr_probs, lr_a.threshold, max_loops))
    lr_summary = summarise_enriched(lr_replay)

    proposed_spec = summary["rule_family_best"]["rule_dual_strategy3_adaptive"]["spec"]
    rule = make_rule_controller(proposed_spec)
    rule_replay = replay_with_policy(
        validation,
        lambda state, history: rule.decide(state, history),
        max_loops,
    )
    rule_summary = summarise_enriched(rule_replay)

    dt_ab = FittedController.load(ROOT / "outputs/expanded/step7_1_controller/models/DT-AB")
    dt_ab_replay = enrich_replay(
        replay_frame(
            validation,
            dt_ab.predict_matrix(matrix_from_frame(validation, dt_ab.feature_names)),
            float(summary["architecture_results"]["DT-AB"]["threshold"]),
            max_loops,
        )
    )

    metrics = [
        "premature_stop_rate",
        "avg_retrieval_steps",
        "evidence_sufficiency_at_termination",
        "correct_stop_rate",
        "recoverable_premature_stop_rate",
    ]
    bootstrap = {
        "proposed_dual_minus_LR-A": {
            metric: fast_question_grouped_bootstrap_delta(
                lr_replay,
                rule_replay,
                metric,
                iterations=int(cfg["bootstrap"]["iterations"]),
                seed=int(cfg["bootstrap"]["seed"]),
            )
            for metric in metrics
        },
        "DT-AB_minus_LR-A": {
            metric: fast_question_grouped_bootstrap_delta(
                lr_replay,
                dt_ab_replay,
                metric,
                iterations=int(cfg["bootstrap"]["iterations"]),
                seed=int(cfg["bootstrap"]["seed"]),
            )
            for metric in metrics
        },
    }

    protocol_b = summary["operating_points"]["protocol_b_equivalent_cost"]
    matched_cost = {
        "DT-A_vs_DT-AB_at_4.0": {
            "DT-A": protocol_b["DT-A"]["4.0"],
            "DT-AB": protocol_b["DT-AB"]["4.0"],
            "note": (
                "At approximately four retrieval steps, DT-AB did not reduce "
                "premature stops relative to DT-A. The 20% operating-point "
                "premature-stop reduction for DT-AB used extra retrieval."
            ),
        }
    }

    selection = {
        "scenario": "C",
        "reason": (
            "No dual-stream controller demonstrated a meaningful reliability-"
            "efficiency advantage over equivalent JEV-only controllers. Dual-stream "
            "logistic regression did not reduce premature stops. The dual-stream "
            "tree lowered premature stops at the 20% operating point only by "
            "retrieving longer; at matched retrieval cost it was not more reliable "
            "than the JEV-only tree. The strongest dual-stream candidate is retained "
            "as the proposed research configuration, and learned JEV-only logistic "
            "regression is retained as the reference and default demonstration policy."
        ),
        "proposed": {
            "name": "rule_dual_strategy3_adaptive",
            "spec": proposed_spec,
            "point": {
                "premature_stop_rate": rule_summary["aggregate"]["premature_stop_rate"],
                "avg_retrieval_steps": rule_summary["aggregate"]["avg_retrieval_steps"],
                "evidence_sufficiency_at_termination": rule_summary["aggregate"][
                    "evidence_sufficiency_at_termination"
                ],
                "correct_stop_rate": rule_summary["aggregate"]["correct_stop_rate"],
            },
            "sequential": rule_summary,
        },
        "jev_only_reference": {
            "name": "LR-A",
            "point": {
                "premature_stop_rate": lr_summary["aggregate"]["premature_stop_rate"],
                "avg_retrieval_steps": lr_summary["aggregate"]["avg_retrieval_steps"],
                "evidence_sufficiency_at_termination": lr_summary["aggregate"][
                    "evidence_sufficiency_at_termination"
                ],
                "correct_stop_rate": lr_summary["aggregate"]["correct_stop_rate"],
            },
            "sequential": lr_summary,
        },
        "default_policy": "jev_only_baseline",
        "matched_cost_correction": matched_cost,
        "selection_defect_corrected": True,
        "original_automated_selection": summary.get("final_selection"),
        "primary_reliability_target": 0.20,
        "margins": cfg["selection"]["margins"],
        "selection_procedure_frozen_before_results": True,
    }

    frozen_root = ROOT / "outputs/expanded/final_controller"
    proposed_dir = frozen_root / "proposed_dual_stream"
    baseline_dir = frozen_root / "jev_only_baseline"
    if proposed_dir.exists():
        shutil.rmtree(proposed_dir)
    if baseline_dir.exists():
        shutil.rmtree(baseline_dir)
    proposed_dir.mkdir(parents=True, exist_ok=True)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    (proposed_dir / "rules.json").write_text(
        json.dumps(proposed_spec, indent=2) + "\n", encoding="utf-8"
    )
    lr_a.config_id = "LR-A"
    lr_a.save(baseline_dir)

    frozen_config = {
        "schema_version": "final_controller_v1",
        "experiment_id": cfg["experiment_id"],
        "frozen": True,
        "sealed_fresh_test_used": False,
        "retrieval_budget": max_loops,
        "selected_stream_b_features": SELECTED_STREAM_B_FEATURES,
        "feature_ordering": {
            "proposed_dual_stream": [
                "jev_score",
                *SELECTED_STREAM_B_FEATURES,
            ],
            "jev_only_baseline": ["jev_score"],
        },
        "default_policy": "jev_only_baseline",
        "policies": {
            "proposed_dual_stream": {
                "policy_name": "proposed_dual_stream",
                "controller_id": proposed_spec["config_id"],
                "kind": "rule_based",
                "artifact_dir": "outputs/expanded/final_controller/proposed_dual_stream",
                "threshold": proposed_spec["params"]["base_threshold"],
                "feature_names": ["jev_score", *SELECTED_STREAM_B_FEATURES],
                "uses_stream_b": True,
                "rule_spec": proposed_spec,
            },
            "jev_only_baseline": {
                "policy_name": "jev_only_baseline",
                "controller_id": "LR-A",
                "kind": "logistic_regression",
                "artifact_dir": "outputs/expanded/final_controller/jev_only_baseline",
                "threshold": 0.64,
                "feature_names": ["jev_score"],
                "uses_stream_b": False,
            },
        },
        "selection": {
            "scenario": selection["scenario"],
            "reason": selection["reason"],
            "proposed": selection["proposed"]["name"],
            "jev_only_reference": selection["jev_only_reference"]["name"],
            "default_policy": selection["default_policy"],
            "selection_defect_corrected": True,
        },
        "dataset": {
            "train_questions": 1000,
            "validation_questions": 300,
            "split_manifest": cfg["split_manifest"],
        },
        "random_seed": cfg["seed"],
        "runtime_dependencies": [
            "scikit-learn",
            "numpy",
            "pandas",
            "spacy",
            "en_core_web_sm",
        ],
        "inference_interface": "src/controller_inference.py::predict_stop",
        "notes": (
            "Both policies remain selectable. The sealed test was not used. "
            "The first automated freeze was corrected because it treated extra "
            "retrieval as a Stream B reliability gain. Further controller "
            "optimisation is closed unless a genuine implementation defect or "
            "leakage issue is found."
        ),
    }
    write_json(frozen_root / "final_controller_config.json", frozen_config)

    state = {
        "question": "runtime-check",
        "jev_score": 0.8,
        "retrieval_step": 2,
        "stream_b_features": {
            name: float(validation.iloc[0][name]) for name in SELECTED_STREAM_B_FEATURES
        },
        "max_retrieval_budget": 6,
        "retrieval_history": [],
    }
    load_check = {
        "default": predict_stop(state, frozen_config),
        "proposed_dual_stream": predict_stop(
            state, frozen_config, policy_name="proposed_dual_stream"
        ),
        "jev_only_baseline": predict_stop(
            state, frozen_config, policy_name="jev_only_baseline"
        ),
    }

    summary["final_selection"] = selection
    summary["corrected_bootstrap"] = bootstrap
    summary["fresh_load_check"] = load_check
    summary["frozen_config_path"] = "outputs/expanded/final_controller/final_controller_config.json"
    write_json(summary_path, summary)
    write_json(
        ROOT / "outputs/expanded/step7_1_controller/results/corrected_selection.json",
        {
            "selection": {
                "scenario": selection["scenario"],
                "reason": selection["reason"],
                "proposed": selection["proposed"]["name"],
                "reference": selection["jev_only_reference"]["name"],
                "default_policy": selection["default_policy"],
                "proposed_metrics": selection["proposed"]["point"],
                "reference_metrics": selection["jev_only_reference"]["point"],
                "proposed_by_condition": rule_summary["by_condition"],
                "reference_by_condition": lr_summary["by_condition"],
            },
            "bootstrap": bootstrap,
            "matched_cost": matched_cost,
            "fresh_load_check": load_check,
        },
    )
    print("Corrected freeze written.")
    print("Scenario C: proposed=rule_dual_strategy3_adaptive reference=LR-A default=jev_only_baseline")
    print(
        "Proposed premature/steps:",
        selection["proposed"]["point"]["premature_stop_rate"],
        selection["proposed"]["point"]["avg_retrieval_steps"],
    )
    print(
        "Reference premature/steps:",
        selection["jev_only_reference"]["point"]["premature_stop_rate"],
        selection["jev_only_reference"]["point"]["avg_retrieval_steps"],
    )


if __name__ == "__main__":
    main()
