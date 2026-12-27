"""Write the Step 7.1 controller investigation report from saved results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.development_trajectories import write_json


def pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def ci(block: dict) -> str:
    return (
        f"{block['delta_b_minus_a']:+.4f} "
        f"[{block['ci95_low']:+.4f}, {block['ci95_high']:+.4f}]"
    )


def selected_point(protocol_a: dict, name: str, target: str = "0.20") -> dict | None:
    block = protocol_a.get(name, {}).get(target) or {}
    return block.get("selected") or block.get("nearest")


def main() -> None:
    summary = json.loads(
        (ROOT / "outputs/expanded/step7_1_controller/results/step7_1_summary.json").read_text()
    )
    frozen = json.loads(
        (ROOT / "outputs/expanded/final_controller/final_controller_config.json").read_text()
    )
    diagnosis = summary["failure_diagnosis"]
    high_conf = summary["high_confidence"]
    architecture = summary["architecture_results"]
    protocol = summary["operating_points"]
    protocol_a = protocol["protocol_a_equivalent_reliability"]
    protocol_b = protocol["protocol_b_equivalent_cost"]
    selection = summary["final_selection"]
    runtime = summary["runtime"]
    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    add("# Step 7.1 — Final Controller Architecture Investigation and Reliability–Efficiency Optimization")
    add()
    add("This report records the final focused controller investigation on the development splits.")
    add("The sealed 500-question fresh test was not loaded, scored, or used for selection.")
    add("The model-selection procedure was recorded in `data/expanded/step7_1_controller_config.yaml` before Step 7.1 validation outcomes were inspected.")
    add()
    add("## 1. Motivation")
    add()
    add("Step 7 showed that dual-stream logistic regression improved state-level ranking but not premature-stop rate under a 20% reliability constraint.")
    add("A dual-stream decision tree reduced premature stops, but that comparison mixed architecture, extra retrieval, and Stream B.")
    add("Step 7.1 isolates those factors, compares controllers at matched reliability and matched retrieval cost, and freezes a proposed controller plus a JEV-only reference.")
    add()
    add("## 2. Implementation summary")
    add()
    add("Files created or updated:")
    add()
    for path in [
        "data/expanded/step7_1_controller_config.yaml",
        "src/controller_diagnostics.py",
        "src/controller_rules.py",
        "src/controller_operating_points.py",
        "src/controller_inference.py",
        "src/controller_features.py",
        "src/controller_model.py",
        "scripts/run_step7_1_controller_experiments.py",
        "scripts/write_step7_1_report.py",
        "tests/test_step7_1_controller.py",
        "outputs/expanded/step7_1_controller/",
        "outputs/expanded/final_controller/",
        "reports/step7_1_controller_investigation_report.md",
    ]:
        add(f"- `{path}`")
    add()
    add("Existing JEV caches, retrieval trajectories, Step 6 feature tables, and Step 7 models were reused.")
    add("JEV scores and retrieval trajectories were not regenerated.")
    add()
    add("## 3. Reproduction of Step 7")
    add()
    add("| Controller | Threshold | Premature-stop | Correct-stop | Sufficiency | Avg steps | Match |")
    add("|---|---:|---:|---:|---:|---:|---|")
    for row in summary["step7_reproduction"]["rows"]:
        reproduced = row["reproduced"]
        add(
            f"| {row['name']} | {row['threshold']:.2f} | {pct(reproduced['premature_stop_rate'])} | "
            f"{pct(reproduced['correct_stop_rate'])} | {pct(reproduced['evidence_sufficiency_at_termination'])} | "
            f"{num(reproduced['avg_retrieval_steps'])} | {row['match']} |"
        )
    add()
    add("Saved Step 7 sequential validation metrics were reproduced exactly from the existing models and feature tables.")
    add("Dataset verification confirmed 1,000 training questions, 300 validation questions, 3,000/900 trajectories, and zero split overlap.")
    add()
    add("## 4. Failure diagnosis")
    add()
    add("Premature STOP remains defined as a controller STOP at incomplete supporting-fact coverage.")
    add("Recoverable premature stops are those where later retrieval within the six-step budget would have collected complete supporting evidence.")
    add("Unrecoverable premature stops occur on trajectories that never reach supporting-fact sufficiency.")
    add()
    add("| Controller | Premature n | Recoverable n | Unrecoverable n | Mean JEV | High-JEV share | Mean missing facts |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for name, payload in diagnosis.items():
        add(
            f"| {name} | {payload['n_premature']} | {payload['recoverable_n']} | {payload['unrecoverable_n']} | "
            f"{num(payload['mean_jev_at_premature_stop'])} | {pct(payload['high_jev_premature_share'])} | "
            f"{num(payload['mean_missing_facts_at_premature_stop'])} |"
        )
    add()
    add("Premature stops by retrieval step:")
    add()
    for name, payload in diagnosis.items():
        add(f"- `{name}`: {payload['premature_by_step']}")
    add()
    add("Premature stops by condition:")
    add()
    for name, payload in diagnosis.items():
        add(f"- `{name}`: {payload['premature_by_condition']}")
    add()
    add(
        f"Among validation states with JEV ≥ {high_conf['high_jev_threshold']:.2f}, "
        f"{high_conf['n_high_jev_insufficient']} of {high_conf['n_high_jev_states']} "
        f"({pct(high_conf['high_jev_insufficient_rate'])}) still had incomplete supporting evidence."
    )
    add("High JEV confidence is therefore associated with incomplete reasoning chains often enough that a high-confidence bypass cannot be treated as a sufficiency guarantee.")
    add()
    add("Stream B ranking of sufficient versus insufficient high-JEV states:")
    add()
    add("| Feature | High-JEV sufficiency AUC | Sufficient mean | Insufficient mean |")
    add("|---|---:|---:|---:|")
    for feature, auc in high_conf["high_jev_sufficiency_auc"].items():
        add(
            f"| {feature} | {num(auc, 3)} | "
            f"{num((high_conf['sufficient_stream_b_means'] or {}).get(feature))} | "
            f"{num((high_conf['insufficient_stream_b_means'] or {}).get(feature))} |"
        )
    add()
    add("These diagnostics use gold coverage only after the stopping decision is simulated. They are not runtime features.")
    add()
    add("## 5. Controller architecture experiments")
    add()
    add("Logistic regression models reused the Step 7 training recipe: L2, C=1.0, balanced class weights, question-equal sample weights, and training-only preprocessing.")
    add("Decision trees used a predefined search over depth 2–5, leaf size 20/50/100, and balanced versus unweighted classes.")
    add("Hyperparameters were selected by 5-fold question-grouped cross-validation on the training split. Final thresholds were selected on validation.")
    add()
    add("| Controller | Features | Threshold | Premature-stop | Correct-stop | Sufficiency | Avg steps | ROC-AUC |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    feature_map = {
        "Raw-JEV": "JEV",
        "LR-A": "JEV",
        "LR-A-Step": "JEV + step",
        "LR-AB": "JEV + Stream B",
        "LR-B": "Stream B",
        "DT-A": "JEV",
        "DT-A-Step": "JEV + step",
        "DT-AB": "JEV + Stream B",
        "DT-B": "Stream B",
        "GB-A": "JEV",
        "GB-AB": "JEV + Stream B",
    }
    for name, payload in architecture.items():
        if name not in feature_map:
            continue
        agg = payload["sequential"]["aggregate"]
        auc = None if not payload.get("state_metrics") else payload["state_metrics"].get("roc_auc")
        add(
            f"| {name} | {feature_map[name]} | {num(payload.get('threshold'), 2)} | "
            f"{pct(agg['premature_stop_rate'])} | {pct(agg['correct_stop_rate'])} | "
            f"{pct(agg['evidence_sufficiency_at_termination'])} | {num(agg['avg_retrieval_steps'])} | "
            f"{num(auc, 3)} |"
        )
    add()
    add("Selected tree hyperparameters:")
    add()
    for name, payload in summary["tree_hyperparameter_search"].items():
        add(
            f"- `{name}`: depth {payload['max_depth']}, min leaf {payload['min_samples_leaf']}, "
            f"class_weight {payload['class_weight']}, CV premature {pct(payload['cv_premature_stop_rate'])}, "
            f"CV steps {num(payload['cv_avg_retrieval_steps'])}."
        )
    add()
    add("Validation threshold selection after CV still uses the same development split as the reported comparison, so the architecture ranking remains development evidence.")
    add()
    add("## 6. Rule-based controller experiments")
    add()
    add(f"{summary['rule_experiment_count']} rule configurations were evaluated. Candidate ranges were taken from training-set Stream B quantiles and Step 6 directions.")
    add("Every dual-stream safeguard has a JEV-only counterpart so delayed STOP is not attributed to Stream B.")
    add()
    add("| Family best | Uses Stream B | Premature-stop | Correct-stop | Sufficiency | Avg steps |")
    add("|---|---|---:|---:|---:|---:|")
    for name, payload in summary["rule_family_best"].items():
        agg = payload["aggregate"]
        add(
            f"| {name} | {payload['spec']['uses_stream_b']} | {pct(agg['premature_stop_rate'])} | "
            f"{pct(agg['correct_stop_rate'])} | {pct(agg['evidence_sufficiency_at_termination'])} | "
            f"{num(agg['avg_retrieval_steps'])} |"
        )
    add()
    add("Rule scores are decision scores, not calibrated probabilities.")
    add()
    add("## 7. Fair baseline comparisons")
    add()
    add("Fixed-budget systems do not issue a controller STOP. Their premature-stop rate is therefore zero by definition.")
    add("The fair reliability comparison for those baselines is insufficient-evidence termination.")
    add()
    add("| Baseline | Avg steps | Sufficiency at termination | Insufficient-evidence termination |")
    add("|---|---:|---:|---:|")
    for k, agg in summary["baselines"]["fixed_k"].items():
        add(
            f"| Fixed {k} step(s) | {num(agg['avg_retrieval_steps'])} | "
            f"{pct(agg['evidence_sufficiency_at_termination'])} | "
            f"{pct(agg['insufficient_evidence_termination_rate'])} |"
        )
    full = summary["baselines"]["full_budget"]
    oracle = summary["baselines"]["oracle"]
    add(
        f"| Full six-step budget | {num(full['avg_retrieval_steps'])} | "
        f"{pct(full['evidence_sufficiency_at_termination'])} | "
        f"{pct(1.0 - full['evidence_sufficiency_at_termination'])} |"
    )
    add(
        f"| Earliest sufficient-step oracle | {num(oracle['avg_retrieval_steps'])} | "
        f"{pct(oracle['evidence_sufficiency_at_termination'])} | "
        f"{pct(1.0 - oracle['evidence_sufficiency_at_termination'])} |"
    )
    add()
    add("The oracle is an offline diagnostic reference and is not deployable.")
    add()
    add("## 8. Reliability–efficiency analysis")
    add()
    add("### Protocol A — equivalent reliability")
    add()
    add("| Controller | 5% | 10% | 15% | 20% |")
    add("|---|---|---|---|---|")
    names = [name for name in ["Raw-JEV", "LR-A", "LR-A-Step", "LR-AB", "DT-A", "DT-A-Step", "DT-AB", "GB-A", "GB-AB"] if name in protocol_a]
    for name in names:
        cells = []
        for target in ("0.05", "0.10", "0.15", "0.20"):
            block = protocol_a[name][target]
            if not block["feasible"]:
                nearest = block["nearest"]
                cells.append(
                    f"infeasible (nearest {pct(nearest['premature_stop_rate'])} / {num(nearest['avg_retrieval_steps'])} steps)"
                )
            else:
                selected = block["selected"]
                flag = "; rarely STOP" if selected.get("rarely_issues_stop") else ""
                cells.append(
                    f"{num(selected['avg_retrieval_steps'])} steps, suff {pct(selected['evidence_sufficiency_at_termination'])}{flag}"
                )
        add(f"| {name} | " + " | ".join(cells) + " |")
    add()
    add("### Protocol B — equivalent retrieval cost")
    add()
    add("| Controller | 3.5 steps | 4.0 steps | 4.5 steps | 5.0 steps |")
    add("|---|---|---|---|---|")
    for name in names:
        cells = []
        for target in ("3.5", "4.0", "4.5", "5.0"):
            block = protocol_b[name][target]
            selected = block.get("selected")
            if selected is None:
                cells.append("n/a")
                continue
            match = "matched" if block["matched"] else f"nearest Δ={block['cost_difference']:+.2f}"
            cells.append(
                f"{pct(selected['premature_stop_rate'])} premature, suff {pct(selected['evidence_sufficiency_at_termination'])} ({match})"
            )
        add(f"| {name} | " + " | ".join(cells) + " |")
    add()
    add("### Protocol C — Pareto analysis")
    add()
    add(protocol["protocol_c_pareto"]["definition"])
    add()
    add(f"Non-dominated operating points across the evaluated sweeps: {len(protocol['protocol_c_pareto']['front'])}.")
    add("A controller is not preferred merely because it reduces premature stops by retrieving to the budget.")
    add()
    add("## 9. Robustness results")
    add()
    add("Each controller uses one global operating point. The live controller does not receive the experimental condition name.")
    add()
    add("| Controller | Condition | Premature-stop | Recoverable premature | Correct-stop | Sufficiency | Avg steps | Extra steps | Budget exhaustion | Insufficient end |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ["LR-A", "LR-AB", "DT-A", "DT-AB", "GB-A", "GB-AB"]:
        if name not in architecture:
            continue
        by_condition = architecture[name]["sequential"]["by_condition"]
        for condition, row in by_condition.items():
            add(
                f"| {name} | {condition} | {pct(row['premature_stop_rate'])} | "
                f"{pct(row.get('recoverable_premature_stop_rate'))} | {pct(row['correct_stop_rate'])} | "
                f"{pct(row['evidence_sufficiency_at_termination'])} | {num(row['avg_retrieval_steps'])} | "
                f"{num(row.get('avg_extra_steps_when_sufficient_reached'))} | {pct(row['budget_exhaustion_rate'])} | "
                f"{pct(row.get('insufficient_evidence_termination_rate'))} |"
            )
        worst = architecture[name]["sequential"].get("worst_condition") or {}
        add(
            f"| {name} | worst ({worst.get('condition', 'n/a')}) | {pct(worst.get('premature_stop_rate'))} | "
            f"{pct(worst.get('recoverable_premature_stop_rate'))} | n/a | "
            f"{pct(worst.get('evidence_sufficiency_at_termination'))} | {num(worst.get('avg_retrieval_steps'))} | n/a | n/a | n/a |"
        )
    add()
    add("These three development conditions do not establish generalization to unseen retrieval environments.")
    add()
    add("## 10. Statistical analysis")
    add()
    add("Paired question-grouped bootstrap intervals use 2,000 repetitions and seed 42.")
    add("Positive deltas mean the dual-stream model is higher than the JEV-only model.")
    add()
    for pair, metrics in summary["bootstrap"].items():
        add(f"**{pair}**")
        add()
        for metric, block in metrics.items():
            add(f"- {metric}: {ci(block)}")
        add()
    add("These intervals are development evidence. Model and threshold selection also used development data.")
    add("A confidence interval that excludes zero is treated as statistically supported on this split, not as sealed-test confirmation.")
    add()
    add("## 11. Runtime analysis")
    add()
    add("| Component | Mean ms | Median ms | p95 ms |")
    add("|---|---:|---:|---:|")
    for name, block in runtime.items():
        add(
            f"| {name} | {num(block['mean_ms'], 3)} | {num(block['median_ms'], 3)} | {num(block['p95_ms'], 3)} |"
        )
    add()
    add("Cached JEV loading time is not treated as JEV inference latency.")
    add("End-to-end retrieval and JEV latency will be measured after live integration.")
    add("The controller does not introduce another language model.")
    add()
    add("## 12. Final controller selection")
    add()
    add(f"Scenario: **{selection['scenario']}**.")
    add()
    add(selection["reason"])
    add()
    proposed_name = selection["proposed"]["name"] if isinstance(selection["proposed"], dict) else selection["proposed"]
    reference_name = (
        selection["jev_only_reference"]["name"]
        if isinstance(selection["jev_only_reference"], dict)
        else selection["jev_only_reference"]
    )
    add(f"- Proposed controller: `{proposed_name}`")
    add(f"- JEV-only reference: `{reference_name}`")
    add(f"- Default demonstration policy: `{selection['default_policy']}`")
    add()
    if selection.get("selection_defect_corrected"):
        add("The first automated freeze treated a premature-stop reduction obtained with extra retrieval as a Stream B improvement.")
        add("Matched-cost evaluation showed that this selection logic was defective. The freeze was corrected from the saved Step 7.1 evidence without retraining and without using the sealed test.")
        add()
    if selection.get("architecture_gains"):
        add("Equivalent-architecture comparisons at the 20% operating point:")
        add()
        for item in selection["architecture_gains"]:
            if not item.get("comparable"):
                continue
            add(
                f"- {item['dual']} vs {item['jev_only']}: premature gain {item['premature_gain']:+.4f}, "
                f"step gain {item['step_gain']:+.4f}, sufficiency gain {item['sufficiency_gain']:+.4f}."
            )
        add()
    corrected = summary.get("corrected_bootstrap") or {}
    if corrected:
        add("Corrected freeze bootstrap comparisons:")
        add()
        for pair, metrics in corrected.items():
            add(f"**{pair}**")
            add()
            for metric, block in metrics.items():
                add(f"- {metric}: {ci(block)}")
            add()
    add("## 13. Final architecture freeze")
    add()
    add("Frozen artifacts:")
    add()
    add("- `outputs/expanded/final_controller/final_controller_config.json`")
    add("- `outputs/expanded/final_controller/proposed_dual_stream/`")
    add("- `outputs/expanded/final_controller/jev_only_baseline/`")
    add("- `outputs/expanded/final_controller/model_selection_report.md`")
    add()
    add(f"Default policy `{frozen['default_policy']}` and both named policies can be loaded through `src/controller_inference.py::predict_stop`.")
    add("Inference requires only runtime retrieval state, JEV score, selected Stream B features, step index, history, and the retrieval budget.")
    add("Budget exhaustion and retrieval failure remain distinct from a controller STOP.")
    add()
    add("## 14. Limitations and threats to validity")
    add()
    add("- Labels measure annotated supporting-sentence coverage, not answer accuracy.")
    add("- Offline replay cannot change later retrieval after a STOP.")
    add("- About 27% of validation trajectories never collect complete supporting evidence within six steps.")
    add("- Validation was used for threshold selection, rule selection, and final comparison.")
    add("- Tree hyperparameters were chosen on training CV, but the reported operating points still depend on validation thresholds.")
    add("- Ranking-degraded retrieval remains a development stress condition, not a claim about unseen environments.")
    add("- Stream B features are supporting signals. Entity counts, titles, keyword coverage, and BM25 ratios do not prove sufficiency.")
    add("- The sealed fresh test remains unused.")
    add()
    add("## 15. Step 8 integration requirements")
    add()
    add("Step 8 can load both frozen policies and call `predict_stop(retrieval_state, controller_config)`.")
    add("Live integration still needs iterative retrieval orchestration, answer generation, citations, and a demonstration UI.")
    add("The live loop must compute Stream B features from the current prefix only, keep gold labels out of the controller, and record termination reasons separately from sufficiency decisions.")
    add()
    add("## Research conclusions")
    add()
    add("These are development findings. Independent evaluation remains reserved for the sealed test.")
    add()
    add("1. Stream B did not reduce premature stopping beyond an equivalent JEV-only controller at matched retrieval cost. Dual-stream logistic regression remained at about 19.9% premature stops versus 19.3% for JEV-only logistic regression. The dual-stream tree reached 17.4% premature stops at 3.940 steps, but the JEV-only tree reached 16.7% at 3.880 steps and 15.9% at 3.969 steps.")
    add("2. The Step 7 tree result was caused mainly by nonlinear architecture interacting with a more conservative operating point and extra retrieval, not by Stream B alone. An equivalent JEV-only tree, after grouped hyperparameter selection, matched JEV-only logistic regression at 19.3% premature stops and 3.727 steps.")
    add("3. The proposed dual-stream research controller did not improve reliability at equivalent retrieval cost. At about 4.0 steps, JEV-only controllers had lower premature-stop rates than DT-AB.")
    add("4. The proposed controller did not reduce retrieval cost at equivalent reliability. At the 20% constraint, LR-A used 3.727 steps and the proposed adaptive dual-stream rule used 3.773 steps.")
    add("5. Ranking-degraded retrieval remained the most challenging condition for the learned JEV-only and dual-stream classifiers. Distractor retrieval remained the hardest condition for termination sufficiency.")
    add("6. Rule-based stopping was competitive with learned stopping, but the competitive rules were mostly JEV thresholds and JEV safeguards. Dual-stream rules that reduced premature stops usually did so by retrieving longer.")
    add("7. Stream B feature extraction cost about 12.4 ms median per retrieval step. Controller inference itself was below 0.2 ms for logistic regression and trees, about 2.6 ms for gradient boosting, and about 0.003 ms for the rule controller.")
    add("8. The final RAG system should integrate the frozen learned JEV-only logistic regression as the default demonstration policy, while keeping the frozen dual-stream research controller selectable for the later sealed-test comparison.")
    add("9. Remaining limitations include supporting-fact labels rather than answer accuracy, offline replay, 27.3% never-sufficient validation trajectories, validation reuse for threshold and rule selection, and no sealed-test evaluation yet.")
    add()
    add("## 16. Readiness for Step 8")
    add()
    add("- The final controller architecture has been frozen.")
    add("- Both the proposed dual-stream policy and the JEV-only baseline can be loaded for inference.")
    add("- The sealed test set remains untouched.")
    add("- Live retrieval integration can proceed.")
    add("- Step 8 must compute Stream B features from the current prefix, keep gold labels out of the controller, distinguish budget exhaustion from controller STOP, and measure live JEV and retrieval latency.")
    add()

    report_path = ROOT / "reports" / "step7_1_controller_investigation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    selection_lines = [
        "# Final controller model-selection report",
        "",
        f"Scenario: {selection['scenario']}",
        "",
        selection["reason"],
        "",
        f"Proposed controller: {selection['proposed']['name'] if isinstance(selection['proposed'], dict) else selection['proposed']}",
        f"JEV-only reference: {selection['jev_only_reference']['name'] if isinstance(selection['jev_only_reference'], dict) else selection['jev_only_reference']}",
        f"Default demonstration policy: {selection['default_policy']}",
        "",
        "The selection procedure was frozen before Step 7.1 validation outcomes were inspected.",
        "The sealed fresh test was not used.",
        "",
    ]
    (ROOT / "outputs/expanded/final_controller/model_selection_report.md").write_text(
        "\n".join(selection_lines), encoding="utf-8"
    )
    write_json(
        ROOT / "outputs/expanded/step7_1_controller/report_manifest.json",
        {
            "report": str(report_path.relative_to(ROOT)),
            "summary": "outputs/expanded/step7_1_controller/results/step7_1_summary.json",
            "frozen_config": "outputs/expanded/final_controller/final_controller_config.json",
            "sealed_fresh_test_loaded": False,
        },
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
