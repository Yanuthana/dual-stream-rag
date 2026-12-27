"""Write the Step 7 controller training and validation report from saved results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.development_trajectories import write_json


def pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.1f}%"


def num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def main() -> None:
    summary = json.loads(
        (ROOT / "outputs/expanded/step7_controller/results/step7_summary.json").read_text()
    )
    dataset = summary["dataset"]
    results = summary["full_validation_results"]
    selection = summary["development_selection"]
    size_rows = summary["dataset_size_experiments"]
    bootstrap = summary["bootstrap_dual_minus_jev"]
    lines: list[str] = []

    def add(text: str = "") -> None:
        lines.append(text)

    add("# Step 7 — Dual-Stream Controller Training, Dataset Size Experiments and Threshold Selection")
    add()
    add("This report records development-set controller training and sequential validation.")
    add("It does not evaluate the sealed 500-question fresh test, and it does not measure answer accuracy.")
    add()
    add("## 1. Implementation summary")
    add()
    add("Step 7 trained stopping controllers on the expanded training split and selected thresholds on the 300-question validation split.")
    add("The implementation reuses Step 6 feature tables, cached JEV scores, supporting-fact coverage labels, and the incremental Stream B extractor.")
    add()
    add("Files created:")
    add()
    add("- `data/expanded/step7_controller_config.yaml`")
    add("- `src/controller_features.py`")
    add("- `src/controller_dataset.py`")
    add("- `src/controller_model.py`")
    add("- `src/controller_eval.py`")
    add("- `scripts/run_step7_controller_experiments.py`")
    add("- `scripts/write_step7_controller_report.py`")
    add("- `tests/test_step7_controller.py`")
    add("- `outputs/expanded/step7_controller/`")
    add("- `reports/step7_controller_training_report.md`")
    add()
    add("Historical prototype controllers, Step 6 reports, and earlier trajectory caches were not overwritten.")
    add("The sealed fresh-test file was not opened.")
    add()
    add("Inspection findings recorded before training:")
    add()
    for item in dataset["inconsistencies"]:
        add(f"- {item}")
    add()
    add("## 2. Training dataset verification")
    add()
    train = dataset["train_summary"]
    val = dataset["validation_summary"]
    add("| Split | Questions | Trajectories | States | STOP states | CONTINUE states |")
    add("|---|---:|---:|---:|---:|---:|")
    add(
        f"| Training | {train['n_questions']} | {train['n_trajectories']} | {train['n_states']} | {train['n_stop']} | {train['n_continue']} |"
    )
    add(
        f"| Validation | {val['n_questions']} | {val['n_trajectories']} | {val['n_states']} | {val['n_stop']} | {val['n_continue']} |"
    )
    add()
    add("Each question contributes one trajectory under each of `normal`, `distractor`, and `ranking_degraded`.")
    add("All states from one question remain in the same split. Split-manifest overlaps were zero.")
    add(f"Label alignment against `labels.jsonl` checked {dataset['label_alignment']['checked_states']} states with {dataset['label_alignment']['mismatches']} mismatches.")
    add()
    add("Training class distribution by retrieval condition:")
    add()
    add("| Condition | States | STOP rate |")
    add("|---|---:|---:|")
    for condition, row in train["by_condition"].items():
        add(f"| {condition} | {row['n_states']} | {pct(row['stop_rate'])} |")
    add()
    add("Training class distribution by retrieval step:")
    add()
    add("| Step | States | STOP rate |")
    add("|---|---:|---:|")
    for step, row in train["by_step"].items():
        add(f"| {step} | {row['n_states']} | {pct(row['stop_rate'])} |")
    add()
    add(
        f"Training trajectories that never reached complete supporting-fact coverage: {train['never_sufficient_trajectories']}."
    )
    add(
        f"Validation trajectories that never reached complete supporting-fact coverage: {val['never_sufficient_trajectories']} of {val['n_trajectories']}."
    )
    add(
        f"Most trajectories used the full six-step budget. Training length counts: {train['trajectory_length_counts']}."
    )
    add(
        "Questions with longer trajectories produce more state rows. Training therefore used question-equal sample weights together with balanced class weights."
    )
    add("Selected controller features had no missing or non-finite values on the training split.")
    add()
    add("Leakage controls:")
    add()
    add("- Controller inputs are JEV scores and runtime Stream B features only.")
    add("- Supporting-fact labels are used only as training targets and evaluation outcomes.")
    add("- Median imputation and standard scaling are fitted on the training subset only.")
    add("- Thresholds are selected from sequential validation stopping outcomes.")
    add("- The sealed fresh test was not used for feature selection, training, threshold selection, or evaluation.")
    add()
    add("## 3. Feature selection")
    add()
    add("Step 6 recommended a compact Stream B set after diagnostic analysis:")
    add()
    add("- `entity_accum_unique_count`")
    add("- `n_unique_titles`")
    add("- `question_keyword_coverage`")
    add("- `bm25_mean_ratio_to_first`")
    add()
    add("Those features were retained as the proposed dual-stream inputs because they were the Step 6 compact set, remained computable from the current retrieval prefix, and did not use gold annotations.")
    add("`retrieval_step` was kept as a separate progress baseline rather than as a Stream B feature.")
    add("Constant sentence-overlap features and prototype overlap aliases were excluded.")
    add("spaCy `en_core_web_sm` remains required because accumulated entity counts and question-keyword coverage use the same linguistic cache as Step 6. Step 6 measured mean extraction at about 13 ms per step.")
    add("The live-compatible extractor is `src/controller_features.py::ControllerStreamBExtractor`.")
    add()
    add("Targeted ablations later showed that adding these features improved state-level ranking, but sequential premature-stop rates after reliability-first thresholding did not improve over JEV alone.")
    add()
    add("## 4. Controller training")
    add()
    add("Primary model: L2-regularised logistic regression with `C=1.0`, `class_weight=balanced`, question-equal sample weights, training-only median imputation, and training-only standard scaling.")
    add("A shallow decision tree with `max_depth=3` was trained as a limited alternative on the dual-stream inputs.")
    add("Random seed 42 was used for the full-data fits. Dataset-size experiments used seeds 42, 43, and 44.")
    add()
    add("| Configuration | Inputs | Role |")
    add("|---|---|---|")
    add("| Raw JEV threshold | JEV score | Unlearned Stream A baseline |")
    add("| Learned JEV-only | JEV score | Controlled Stream A baseline |")
    add("| JEV + step | JEV score and retrieval step | Simple progress signal |")
    add("| JEV + selected Stream B | JEV plus four Stream B features | Proposed dual-stream controller |")
    add("| Stream B only | Four Stream B features | Independent diagnostic value |")
    add("| Prototype features retrained | JEV plus historical Stream B features | Expanded-data comparison, not a historical reproduction |")
    add("| JEV + entity/title | JEV plus entity accumulation and unique titles | Ablation |")
    add("| JEV + relevance | JEV plus keyword coverage and BM25 ratio | Ablation |")
    add("| Dual-stream tree | Same inputs as the proposed dual-stream model | Shallow nonlinear alternative |")
    add()
    add("The historical prototype was trained on a different split with F1-based threshold selection. Its original saved results remain in `outputs/jev_eval/` and are not treated as Step 7 validation results.")
    add()
    add("## 5. Dataset size experiment results")
    add()
    add("Nested question subsets of 100, 200, 400, 600, 800, and 1,000 training questions were sampled with three seeds. All condition-specific trajectories of a selected question were included. Every fit was evaluated on the same 300 validation questions.")
    add()
    add("| Training questions | Model | Premature-stop rate | Correct-stop rate | Avg steps | ROC-AUC |")
    add("|---:|---|---:|---:|---:|---:|")
    size_frame = pd.DataFrame(size_rows)
    grouped = (
        size_frame.groupby(["n_train_questions", "model"], as_index=False)
        .agg(
            premature_mean=("premature_stop_rate", "mean"),
            premature_std=("premature_stop_rate", "std"),
            correct_mean=("correct_stop_rate", "mean"),
            correct_std=("correct_stop_rate", "std"),
            steps_mean=("avg_retrieval_steps", "mean"),
            steps_std=("avg_retrieval_steps", "std"),
            auc_mean=("roc_auc", "mean"),
        )
        .sort_values(["n_train_questions", "model"])
    )
    for _, row in grouped.iterrows():
        add(
            "| {size} | {model} | {prem} ± {prem_std} | {corr} ± {corr_std} | {steps} ± {steps_std} | {auc} |".format(
                size=int(row["n_train_questions"]),
                model=row["model"],
                prem=pct(row["premature_mean"]),
                prem_std=pct(0.0 if pd.isna(row["premature_std"]) else row["premature_std"]),
                corr=pct(row["correct_mean"]),
                corr_std=pct(0.0 if pd.isna(row["correct_std"]) else row["correct_std"]),
                steps=num(row["steps_mean"]),
                steps_std=num(0.0 if pd.isna(row["steps_std"]) else row["steps_std"]),
                auc=num(row["auc_mean"], 4),
            )
        )
    add()
    add("The learned JEV-only controller produced the same sequential validation metrics at every training size. Increasing the training set from 100 to 1,000 questions did not change its premature-stop rate, correct-stop rate, or average retrieval steps.")
    add("The dual-stream controller also plateaued quickly. Mean premature-stop rate stayed between 19.5% and 19.9%. Average retrieval steps fell from about 3.95 at 100 questions to about 3.81 at 1,000 questions, while remaining higher than the JEV-only controller.")
    add("Additional training questions did not make the dual-stream controller more reliable than JEV alone, and they did not produce a late improvement after 400 questions.")
    add()
    add("Learning-curve plots:")
    add()
    add("- `outputs/expanded/step7_controller/plots/premature_stop_rate_learning_curve.png`")
    add("- `outputs/expanded/step7_controller/plots/correct_stop_rate_learning_curve.png`")
    add("- `outputs/expanded/step7_controller/plots/avg_retrieval_steps_learning_curve.png`")
    add()
    add("## 6. Threshold selection")
    add()
    reliability = summary["reliability_target"]
    add(
        f"The reliability target was frozen before the threshold sweeps: premature-stop rate ≤ {pct(reliability['max_premature_stop_rate'])} of all validation trajectories."
    )
    add("For each candidate threshold, the controller was replayed sequentially. The first STOP ended the trajectory. A later correct prediction after an earlier incorrect STOP was not counted as success.")
    add("Among thresholds meeting the reliability constraint, the procedure chose the threshold with the fewest average retrieval steps. If no threshold qualified, the fallback was the lowest premature-stop rate, then the fewest steps.")
    add()
    add("| Model | Selected threshold | Constraint met | Premature-stop rate | Avg steps |")
    add("|---|---:|---|---:|---:|")
    for name, payload in results.items():
        agg = payload["sequential"]["aggregate"]
        met = payload["threshold_selection"]["refined"]["constraint_met"]
        add(
            f"| {name} | {payload['threshold']:.2f} | {met} | {pct(agg['premature_stop_rate'])} | {num(agg['avg_retrieval_steps'])} |"
        )
    add()
    selected_name = selection["selected_model"]
    selected = results[selected_name]
    add(
        f"The selected development controller is `{selected_name}` with threshold {selected['threshold']:.2f}."
    )
    add(
        f"On validation trajectories it reached premature-stop rate {pct(selected['sequential']['aggregate']['premature_stop_rate'])} and average retrieval steps {num(selected['sequential']['aggregate']['avg_retrieval_steps'])}."
    )
    add("Threshold plots:")
    add()
    add("- `outputs/expanded/step7_controller/plots/threshold_vs_premature_stop_rate.png`")
    add("- `outputs/expanded/step7_controller/plots/threshold_vs_avg_retrieval_steps.png`")
    add()
    add("## 7. Comparative results")
    add()
    add("All comparisons below use the same 900 validation trajectories and the same reliability-first threshold rule.")
    add()
    add("| Model | Premature-stop | Correct-stop | Sufficiency at end | Avg steps | Extra steps | Budget exhaustion | ROC-AUC | STOP F1 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in [
        "raw_jev_threshold",
        "jev_only_learned",
        "jev_plus_step",
        "jev_plus_stream_b",
        "stream_b_only",
        "prototype_retrained",
        "jev_plus_entity",
        "jev_plus_relevance",
        "jev_plus_stream_b_plus_step",
        "dual_stream_tree",
    ]:
        agg = results[name]["sequential"]["aggregate"]
        state = results[name]["state_metrics"]
        add(
            f"| {name} | {pct(agg['premature_stop_rate'])} | {pct(agg['correct_stop_rate'])} | {pct(agg['evidence_sufficiency_at_termination'])} | {num(agg['avg_retrieval_steps'])} | {num(agg['avg_extra_steps_when_sufficient_reached'])} | {pct(agg['budget_exhaustion_rate'])} | {num(state['roc_auc'], 4)} | {num(state['f1_stop'], 3)} |"
        )
    add()
    budget = summary["baselines"]["fixed_budget"]["aggregate"]
    oracle = summary["baselines"]["earliest_sufficient_oracle"]["aggregate"]
    add(
        f"Fixed-budget retrieval used {num(budget['avg_retrieval_steps'])} steps and ended with complete supporting evidence on {pct(budget['evidence_sufficiency_at_termination'])} of trajectories."
    )
    add(
        f"The earliest-sufficient oracle used {num(oracle['avg_retrieval_steps'])} steps. Never-sufficient trajectories were not assigned a fake oracle stop."
    )
    add()
    jev = results["jev_only_learned"]["sequential"]["aggregate"]
    dual = results["jev_plus_stream_b"]["sequential"]["aggregate"]
    add("Learned JEV-only versus proposed dual-stream:")
    add()
    add(
        f"- Premature-stop rate: JEV-only {pct(jev['premature_stop_rate'])}, dual-stream {pct(dual['premature_stop_rate'])}."
    )
    add(
        f"- Correct-stop rate: JEV-only {pct(jev['correct_stop_rate'])}, dual-stream {pct(dual['correct_stop_rate'])}."
    )
    add(
        f"- Evidence sufficiency at termination: JEV-only {pct(jev['evidence_sufficiency_at_termination'])}, dual-stream {pct(dual['evidence_sufficiency_at_termination'])}."
    )
    add(
        f"- Average retrieval steps: JEV-only {num(jev['avg_retrieval_steps'])}, dual-stream {num(dual['avg_retrieval_steps'])}."
    )
    add()
    prem = bootstrap["premature_stop_rate"]
    steps = bootstrap["avg_retrieval_steps"]
    suff = bootstrap["evidence_sufficiency_at_termination"]
    add("Question-grouped bootstrap, dual-stream minus JEV-only:")
    add()
    add(
        f"- Premature-stop rate delta {prem['delta_b_minus_a']:.4f}, 95% CI [{prem['ci95_low']:.4f}, {prem['ci95_high']:.4f}]."
    )
    add(
        f"- Average retrieval steps delta {steps['delta_b_minus_a']:.4f}, 95% CI [{steps['ci95_low']:.4f}, {steps['ci95_high']:.4f}]."
    )
    add(
        f"- Sufficiency-at-termination delta {suff['delta_b_minus_a']:.4f}, 95% CI [{suff['ci95_low']:.4f}, {suff['ci95_high']:.4f}]."
    )
    add()
    add("The dual-stream controller improved state-level ROC-AUC and issued more correct STOP decisions, but it did not reduce premature stopping. The premature-stop difference is small and the bootstrap interval includes zero. The dual-stream controller used more retrieval steps, and that efficiency difference is more stable.")
    add("The learned JEV-only controller produced the same sequential outcomes as the raw JEV threshold after reliability-first thresholding.")
    add("Stream B alone met the premature-stop constraint only by retrieving much longer, which shows diagnostic signal without useful stopping efficiency.")
    add()
    add("## 8. Robustness analysis")
    add()
    add("Each condition contains 300 validation trajectories from the same 300 questions. Condition rows are paired perturbations, not independent questions.")
    add()
    add("| Model | Condition | Premature-stop | Correct-stop | Sufficiency at end | Avg steps | Extra steps | Budget exhaustion |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for name in ["jev_only_learned", "jev_plus_stream_b"]:
        for condition in ["normal", "distractor", "ranking_degraded"]:
            row = results[name]["sequential"]["by_condition"][condition]
            add(
                f"| {name} | {condition} | {pct(row['premature_stop_rate'])} | {pct(row['correct_stop_rate'])} | {pct(row['evidence_sufficiency_at_termination'])} | {num(row['avg_retrieval_steps'])} | {num(row['avg_extra_steps_when_sufficient_reached'])} | {pct(row['budget_exhaustion_rate'])} |"
            )
    add()
    add("Ranking-degraded retrieval was the most challenging condition for both controllers: it had the highest premature-stop rate and the highest average retrieval steps.")
    add("On normal retrieval, the dual-stream controller had a slightly lower premature-stop rate than JEV-only. On distractor and ranking-degraded retrieval, its premature-stop rate was higher.")
    add("A model trained on all three conditions therefore did not produce a uniform robustness gain from Stream B.")
    add("The dual-stream controller traded a small increase in termination sufficiency for additional retrieval cost, without reducing aggregate premature stops.")
    add()
    add("Condition comparison plot: `outputs/expanded/step7_controller/plots/jev_vs_dual_stream_by_condition.png`.")
    add()
    add("## 9. Limitations")
    add()
    add("- Labels measure annotated supporting-sentence coverage, not answer correctness.")
    add("- Offline replay cannot change later retrieval after a STOP.")
    add("- 27.3% of validation trajectories never collected complete supporting evidence within the six-step budget. No stopping controller can recover those cases.")
    add("- Meeting a 20% premature-stop constraint required conservative thresholds. Both main controllers therefore left recoverable evidence unused relative to the fixed-budget baseline.")
    add("- Ranking-degraded premature-stop rates remained above 20% even when the aggregate validation rate met the constraint.")
    add("- Validation was used for threshold selection, ablation comparison, and development model selection. These results are development evidence, not independent test evidence.")
    add("- The shallow tree reduced premature stops by continuing more often. That is a reliability-efficiency trade-off, not evidence that Stream B solved premature stopping.")
    add("- spaCy entity extraction remains imperfect on HotpotQA titles.")
    add("- The sealed fresh test was not evaluated.")
    add()
    add("## 10. Recommendation for Step 8")
    add()
    add(
        f"The development controller selected for live integration is `{selected_name}`, trained on {selection['selected_training_questions']} questions, with threshold {selected['threshold']:.2f}."
    )
    add(selection["selection_reason"])
    add(selection["training_size_reason"])
    add()
    add("Saved artifacts:")
    add()
    add("- Selected controller: `outputs/expanded/step7_controller/models/selected_development/`")
    add("- Learned JEV-only baseline: `outputs/expanded/step7_controller/models/jev_only_learned/`")
    add("- Dual-stream candidate: `outputs/expanded/step7_controller/models/jev_plus_stream_b/`")
    add("- Inference entry point: `src/controller_model.py::predict_stop`")
    add()
    add("The selected controller is ready for offline-to-live interface integration: it can be loaded in a fresh process and returns a STOP probability, decision, threshold, and diagnostic feature values without labels or future retrieval results.")
    add("Step 8 still needs live iterative retrieval orchestration, answer generation, citations, and a demonstration UI. The dual-stream candidate should remain available for the later sealed-test comparison, but the current validation evidence does not support replacing the JEV-only controller with Stream B for premature-stop reduction.")
    add()
    add("## Research conclusions")
    add()
    add("1. Adding Stream B did not reduce premature stopping beyond JEV alone under the frozen reliability-first validation protocol.")
    add("2. Increasing the training dataset from 100 to 1,000 questions did not improve sequential JEV-only performance and produced only small dual-stream changes that plateaued early.")
    add("3. Conservative thresholds reduced premature stops relative to a 0.50 default, at the cost of more missed stopping opportunities and lower termination sufficiency than full-budget retrieval.")
    add("4. Ranking-degraded retrieval was the most challenging condition.")
    add("5. The selected JEV-only controller is ready for live retrieval integration as a development artifact. The dual-stream research hypothesis remains unresolved on the sealed test and is not supported by the current validation comparison for premature-stop reduction.")
    add()

    report_path = ROOT / "reports" / "step7_controller_training_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        ROOT / "outputs/expanded/step7_controller/report_manifest.json",
        {
            "report": str(report_path.relative_to(ROOT)),
            "sealed_fresh_test_loaded": False,
            "selected_model": selected_name,
            "answer_accuracy": "not_measured",
        },
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
