# Step 7.1 — Final Controller Architecture Investigation and Reliability–Efficiency Optimization

This report records the final focused controller investigation on the development splits.
The sealed 500-question fresh test was not loaded, scored, or used for selection.
The model-selection procedure was recorded in `data/expanded/step7_1_controller_config.yaml` before Step 7.1 validation outcomes were inspected.

## 1. Motivation

Step 7 showed that dual-stream logistic regression improved state-level ranking but not premature-stop rate under a 20% reliability constraint.
A dual-stream decision tree reduced premature stops, but that comparison mixed architecture, extra retrieval, and Stream B.
Step 7.1 isolates those factors, compares controllers at matched reliability and matched retrieval cost, and freezes a proposed controller plus a JEV-only reference.

## 2. Implementation summary

Files created or updated:

- `data/expanded/step7_1_controller_config.yaml`
- `src/controller_diagnostics.py`
- `src/controller_rules.py`
- `src/controller_operating_points.py`
- `src/controller_inference.py`
- `src/controller_features.py`
- `src/controller_model.py`
- `scripts/run_step7_1_controller_experiments.py`
- `scripts/write_step7_1_report.py`
- `tests/test_step7_1_controller.py`
- `outputs/expanded/step7_1_controller/`
- `outputs/expanded/final_controller/`
- `reports/step7_1_controller_investigation_report.md`

Existing JEV caches, retrieval trajectories, Step 6 feature tables, and Step 7 models were reused.
JEV scores and retrieval trajectories were not regenerated.

## 3. Reproduction of Step 7

| Controller | Threshold | Premature-stop | Correct-stop | Sufficiency | Avg steps | Match |
|---|---:|---:|---:|---:|---:|---|
| raw_jev_threshold | 0.76 | 19.3% | 43.0% | 61.1% | 3.727 | True |
| jev_only_learned | 0.64 | 19.3% | 43.0% | 61.1% | 3.727 | True |
| jev_plus_step | 0.59 | 20.0% | 55.6% | 64.1% | 3.841 | True |
| jev_plus_stream_b | 0.58 | 19.9% | 53.4% | 63.3% | 3.814 | True |
| stream_b_only | 0.69 | 19.0% | 48.9% | 68.7% | 5.220 | True |
| dual_stream_tree | 0.70 | 12.2% | 36.2% | 66.0% | 4.212 | True |

Saved Step 7 sequential validation metrics were reproduced exactly from the existing models and feature tables.
Dataset verification confirmed 1,000 training questions, 300 validation questions, 3,000/900 trajectories, and zero split overlap.

## 4. Failure diagnosis

Premature STOP remains defined as a controller STOP at incomplete supporting-fact coverage.
Recoverable premature stops are those where later retrieval within the six-step budget would have collected complete supporting evidence.
Unrecoverable premature stops occur on trajectories that never reach supporting-fact sufficiency.

| Controller | Premature n | Recoverable n | Unrecoverable n | Mean JEV | High-JEV share | Mean missing facts |
|---|---:|---:|---:|---:|---:|---:|
| jev_only_learned | 174 | 104 | 70 | 0.876 | 100.0% | 1.224 |
| jev_plus_stream_b | 179 | 84 | 95 | 0.835 | 84.4% | 1.212 |
| dual_stream_tree | 110 | 60 | 50 | 0.929 | 100.0% | 1.173 |

Premature stops by retrieval step:

- `jev_only_learned`: {'0': 82, '1': 41, '2': 24, '3': 12, '4': 13, '5': 2}
- `jev_plus_stream_b`: {'0': 37, '1': 36, '2': 37, '3': 31, '4': 23, '5': 15}
- `dual_stream_tree`: {'0': 55, '1': 24, '2': 12, '3': 10, '4': 5, '5': 4}

Premature stops by condition:

- `jev_only_learned`: {'normal': 58, 'distractor': 54, 'ranking_degraded': 62}
- `jev_plus_stream_b`: {'distractor': 60, 'normal': 53, 'ranking_degraded': 66}
- `dual_stream_tree`: {'distractor': 34, 'normal': 39, 'ranking_degraded': 37}

Among validation states with JEV ≥ 0.70, 568 of 2658 (21.4%) still had incomplete supporting evidence.
High JEV confidence is therefore associated with incomplete reasoning chains often enough that a high-confidence bypass cannot be treated as a sufficiency guarantee.

Stream B ranking of sufficient versus insufficient high-JEV states:

| Feature | High-JEV sufficiency AUC | Sufficient mean | Insufficient mean |
|---|---:|---:|---:|
| jev_score | 0.642 | n/a | n/a |
| entity_accum_unique_count | 0.684 | 39.733 | 28.542 |
| n_unique_titles | 0.640 | 7.723 | 6.526 |
| question_keyword_coverage | 0.552 | 0.936 | 0.911 |
| bm25_mean_ratio_to_first | 0.367 | 0.844 | 1.051 |

These diagnostics use gold coverage only after the stopping decision is simulated. They are not runtime features.

## 5. Controller architecture experiments

Logistic regression models reused the Step 7 training recipe: L2, C=1.0, balanced class weights, question-equal sample weights, and training-only preprocessing.
Decision trees used a predefined search over depth 2–5, leaf size 20/50/100, and balanced versus unweighted classes.
Hyperparameters were selected by 5-fold question-grouped cross-validation on the training split. Final thresholds were selected on validation.

| Controller | Features | Threshold | Premature-stop | Correct-stop | Sufficiency | Avg steps | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Raw-JEV | JEV | 0.76 | 19.3% | 43.0% | 61.1% | 3.727 | 0.860 |
| LR-A | JEV | 0.64 | 19.3% | 43.0% | 61.1% | 3.727 | 0.860 |
| LR-A-Step | JEV + step | 0.59 | 20.0% | 55.6% | 64.1% | 3.841 | 0.876 |
| LR-AB | JEV + Stream B | 0.58 | 19.9% | 53.4% | 63.3% | 3.814 | 0.883 |
| LR-B | Stream B | 0.69 | 19.0% | 48.9% | 68.7% | 5.220 | 0.754 |
| DT-A | JEV | 0.60 | 19.3% | 43.0% | 61.1% | 3.727 | 0.859 |
| DT-A-Step | JEV + step | 0.57 | 20.0% | 56.7% | 64.3% | 3.973 | 0.874 |
| DT-AB | JEV + Stream B | 0.56 | 17.4% | 52.7% | 64.7% | 3.940 | 0.874 |
| DT-B | Stream B | 0.69 | 13.2% | 35.6% | 70.1% | 5.450 | 0.741 |
| GB-A | JEV | 0.56 | 20.0% | 43.2% | 60.6% | 3.689 | 0.859 |
| GB-AB | JEV + Stream B | 0.58 | 19.4% | 52.9% | 63.1% | 3.812 | 0.883 |

Selected tree hyperparameters:

- `DT-A`: depth 5, min leaf 50, class_weight None, CV premature 18.1%, CV steps 3.800.
- `DT-A-Step`: depth 5, min leaf 50, class_weight None, CV premature 19.0%, CV steps 3.864.
- `DT-AB`: depth 5, min leaf 20, class_weight balanced, CV premature 19.1%, CV steps 3.855.
- `DT-B`: depth 5, min leaf 20, class_weight balanced, CV premature 19.2%, CV steps 4.765.

Validation threshold selection after CV still uses the same development split as the reported comparison, so the architecture ranking remains development evidence.

## 6. Rule-based controller experiments

72 rule configurations were evaluated. Candidate ranges were taken from training-set Stream B quantiles and Step 6 directions.
Every dual-stream safeguard has a JEV-only counterpart so delayed STOP is not attributed to Stream B.

| Family best | Uses Stream B | Premature-stop | Correct-stop | Sufficiency | Avg steps |
|---|---|---:|---:|---:|---:|
| rule_jev_jev_only_rule | False | 19.3% | 43.0% | 61.1% | 3.727 |
| rule_jev_jev_only_safeguard | False | 18.6% | 47.7% | 62.9% | 3.827 |
| rule_dual_strategy4_dual_safeguard | True | 12.1% | 42.3% | 67.4% | 4.601 |
| rule_dual_strategy1_progress_verify | True | 15.0% | 50.3% | 66.1% | 4.251 |
| rule_jev_strategy2_jev_only | False | 19.3% | 43.0% | 61.1% | 3.727 |
| rule_dual_strategy2_two_level | True | 16.9% | 45.9% | 63.3% | 3.859 |
| rule_jev_strategy3_jev_only | False | 17.2% | 40.6% | 62.6% | 3.888 |
| rule_dual_strategy3_adaptive | True | 19.0% | 43.8% | 61.6% | 3.773 |

Rule scores are decision scores, not calibrated probabilities.

## 7. Fair baseline comparisons

Fixed-budget systems do not issue a controller STOP. Their premature-stop rate is therefore zero by definition.
The fair reliability comparison for those baselines is insufficient-evidence termination.

| Baseline | Avg steps | Sufficiency at termination | Insufficient-evidence termination |
|---|---:|---:|---:|
| Fixed 1 step(s) | 1.000 | 16.9% | 83.1% |
| Fixed 2 step(s) | 2.000 | 38.3% | 61.7% |
| Fixed 3 step(s) | 2.998 | 49.0% | 51.0% |
| Fixed 4 step(s) | 3.996 | 58.2% | 41.8% |
| Fixed 5 step(s) | 4.993 | 66.0% | 34.0% |
| Fixed 6 step(s) | 5.989 | 72.7% | 27.3% |
| Full six-step budget | 5.989 | 72.7% | 27.3% |
| Earliest sufficient-step oracle | 3.716 | 72.7% | 27.3% |

The oracle is an offline diagnostic reference and is not deployable.

## 8. Reliability–efficiency analysis

### Protocol A — equivalent reliability

| Controller | 5% | 10% | 15% | 20% |
|---|---|---|---|---|
| Raw-JEV | 5.269 steps, suff 71.3%; rarely STOP | 4.388 steps, suff 67.7% | 4.031 steps, suff 64.3% | 3.727 steps, suff 61.1% |
| LR-A | 5.671 steps, suff 71.9%; rarely STOP | 4.460 steps, suff 67.8% | 4.031 steps, suff 64.3% | 3.727 steps, suff 61.1% |
| LR-A-Step | 5.857 steps, suff 72.6%; rarely STOP | 5.128 steps, suff 70.3% | 4.369 steps, suff 66.8% | 3.841 steps, suff 64.1% |
| LR-AB | 5.438 steps, suff 71.9% | 4.827 steps, suff 69.6% | 4.188 steps, suff 66.8% | 3.814 steps, suff 63.3% |
| DT-A | 5.679 steps, suff 71.9%; rarely STOP | 4.466 steps, suff 67.8% | 4.138 steps, suff 65.3% | 3.727 steps, suff 61.1% |
| DT-A-Step | 5.308 steps, suff 71.4% | 4.543 steps, suff 68.8% | 4.169 steps, suff 66.0% | 3.973 steps, suff 64.3% |
| DT-AB | 5.857 steps, suff 72.6%; rarely STOP | 4.854 steps, suff 69.7% | 4.199 steps, suff 66.0% | 3.940 steps, suff 64.7% |
| GB-A | 5.679 steps, suff 71.9%; rarely STOP | 4.393 steps, suff 67.7% | 4.138 steps, suff 65.3% | 3.689 steps, suff 60.6% |
| GB-AB | 5.234 steps, suff 71.6% | 4.667 steps, suff 69.0% | 4.111 steps, suff 66.0% | 3.812 steps, suff 63.1% |

### Protocol B — equivalent retrieval cost

| Controller | 3.5 steps | 4.0 steps | 4.5 steps | 5.0 steps |
|---|---|---|---|---|
| Raw-JEV | 23.4% premature, suff 58.6% (matched) | 15.3% premature, suff 63.9% (matched) | 9.4% premature, suff 67.8% (matched) | 5.6% premature, suff 69.9% (matched) |
| LR-A | 23.4% premature, suff 58.6% (matched) | 15.3% premature, suff 63.9% (matched) | 9.4% premature, suff 67.8% (matched) | 5.6% premature, suff 69.9% (matched) |
| LR-A-Step | 25.3% premature, suff 60.2% (matched) | 17.8% premature, suff 65.2% (matched) | 14.7% premature, suff 66.9% (matched) | 10.4% premature, suff 69.8% (matched) |
| LR-AB | 25.3% premature, suff 60.0% (matched) | 17.4% premature, suff 65.1% (matched) | 12.2% premature, suff 68.4% (matched) | 9.0% premature, suff 70.0% (matched) |
| DT-A | 24.2% premature, suff 57.9% (matched) | 15.9% premature, suff 63.6% (matched) | 9.4% premature, suff 67.8% (matched) | 5.6% premature, suff 69.9% (matched) |
| DT-A-Step | 25.1% premature, suff 61.0% (matched) | 20.0% premature, suff 64.3% (matched) | 8.9% premature, suff 68.8% (matched) | 7.4% premature, suff 70.2% (matched) |
| DT-AB | 22.9% premature, suff 60.3% (matched) | 17.4% premature, suff 64.7% (matched) | 11.9% premature, suff 67.6% (matched) | 6.4% premature, suff 70.2% (matched) |
| GB-A | 24.1% premature, suff 58.0% (matched) | 15.9% premature, suff 63.6% (matched) | 9.4% premature, suff 67.8% (matched) | 5.6% premature, suff 69.9% (matched) |
| GB-AB | 24.8% premature, suff 60.2% (matched) | 16.3% premature, suff 64.9% (matched) | 11.1% premature, suff 68.0% (matched) | 6.0% premature, suff 70.6% (matched) |

### Protocol C — Pareto analysis

A point dominates another when it has a lower or equal premature-stop rate, lower or equal average retrieval steps, and higher or equal evidence sufficiency at termination, with at least one strict improvement.

Non-dominated operating points across the evaluated sweeps: 615.
A controller is not preferred merely because it reduces premature stops by retrieving to the budget.

## 9. Robustness results

Each controller uses one global operating point. The live controller does not receive the experimental condition name.

| Controller | Condition | Premature-stop | Recoverable premature | Correct-stop | Sufficiency | Avg steps | Extra steps | Budget exhaustion | Insufficient end |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LR-A | distractor | 18.0% | 9.0% | 40.7% | 56.0% | 3.830 | 0.718 | 41.3% | 44.0% |
| LR-A | normal | 19.3% | 13.3% | 47.0% | 66.0% | 3.373 | 0.735 | 33.0% | 34.0% |
| LR-A | ranking_degraded | 20.7% | 12.3% | 41.3% | 61.3% | 3.977 | 0.692 | 37.3% | 38.7% |
| LR-A | worst (ranking_degraded) | 20.7% | 12.3% | n/a | 61.3% | 3.977 | n/a | n/a | n/a |
| LR-AB | distractor | 20.0% | 8.0% | 49.7% | 57.0% | 3.893 | 0.713 | 30.3% | 43.0% |
| LR-AB | normal | 17.7% | 9.7% | 58.0% | 69.7% | 3.547 | 0.824 | 24.0% | 30.3% |
| LR-AB | ranking_degraded | 22.0% | 10.3% | 52.7% | 63.3% | 4.003 | 0.656 | 25.0% | 36.7% |
| LR-AB | worst (ranking_degraded) | 22.0% | 10.3% | n/a | 63.3% | 4.003 | n/a | n/a | n/a |
| DT-A | distractor | 18.0% | 9.0% | 40.7% | 56.0% | 3.830 | 0.718 | 41.3% | 44.0% |
| DT-A | normal | 19.3% | 13.3% | 47.0% | 66.0% | 3.373 | 0.735 | 33.0% | 34.0% |
| DT-A | ranking_degraded | 20.7% | 12.3% | 41.3% | 61.3% | 3.977 | 0.692 | 37.3% | 38.7% |
| DT-A | worst (ranking_degraded) | 20.7% | 12.3% | n/a | 61.3% | 3.977 | n/a | n/a | n/a |
| DT-AB | distractor | 16.0% | 5.7% | 49.0% | 59.3% | 4.060 | 0.851 | 35.0% | 40.7% |
| DT-AB | normal | 15.7% | 8.3% | 58.3% | 71.0% | 3.640 | 0.866 | 25.3% | 29.0% |
| DT-AB | ranking_degraded | 20.7% | 10.0% | 50.7% | 63.7% | 4.120 | 0.774 | 28.3% | 36.3% |
| DT-AB | worst (ranking_degraded) | 20.7% | 10.0% | n/a | 63.7% | 4.120 | n/a | n/a | n/a |
| GB-A | distractor | 18.0% | 9.0% | 41.3% | 56.0% | 3.810 | 0.703 | 40.7% | 44.0% |
| GB-A | normal | 20.0% | 14.0% | 47.7% | 65.3% | 3.333 | 0.697 | 31.7% | 34.7% |
| GB-A | ranking_degraded | 22.0% | 13.3% | 40.7% | 60.3% | 3.923 | 0.674 | 36.7% | 39.7% |
| GB-A | worst (ranking_degraded) | 22.0% | 13.3% | n/a | 60.3% | 3.923 | n/a | n/a | n/a |
| GB-AB | distractor | 18.3% | 7.0% | 49.3% | 58.0% | 3.960 | 0.779 | 32.3% | 42.0% |
| GB-AB | normal | 17.3% | 10.0% | 58.3% | 69.3% | 3.510 | 0.782 | 24.0% | 30.7% |
| GB-AB | ranking_degraded | 22.7% | 11.7% | 51.0% | 62.0% | 3.967 | 0.638 | 26.0% | 38.0% |
| GB-AB | worst (ranking_degraded) | 22.7% | 11.7% | n/a | 62.0% | 3.967 | n/a | n/a | n/a |

These three development conditions do not establish generalization to unseen retrieval environments.

## 10. Statistical analysis

Paired question-grouped bootstrap intervals use 2,000 repetitions and seed 42.
Positive deltas mean the dual-stream model is higher than the JEV-only model.

**LR-AB_minus_LR-A**

- premature_stop_rate: +0.0056 [-0.0156, +0.0267]
- avg_retrieval_steps: +0.0878 [+0.0189, +0.1578]
- evidence_sufficiency_at_termination: +0.0222 [+0.0067, +0.0389]
- correct_stop_rate: +0.1044 [+0.0778, +0.1311]
- recoverable_premature_stop_rate: -0.0222 [-0.0389, -0.0067]

**DT-AB_minus_DT-A**

- premature_stop_rate: -0.0189 [-0.0367, -0.0022]
- avg_retrieval_steps: +0.2133 [+0.1333, +0.2922]
- evidence_sufficiency_at_termination: +0.0356 [+0.0211, +0.0522]
- correct_stop_rate: +0.0967 [+0.0722, +0.1222]
- recoverable_premature_stop_rate: -0.0356 [-0.0522, -0.0211]

**DT-AB_minus_DT-A-Step**

- premature_stop_rate: -0.0256 [-0.0444, -0.0078]
- avg_retrieval_steps: -0.0333 [-0.0934, +0.0311]
- evidence_sufficiency_at_termination: +0.0033 [-0.0100, +0.0167]
- correct_stop_rate: -0.0400 [-0.0600, -0.0200]
- recoverable_premature_stop_rate: -0.0033 [-0.0167, +0.0100]

**GB-AB_minus_GB-A**

- premature_stop_rate: -0.0056 [-0.0267, +0.0156]
- avg_retrieval_steps: +0.1233 [+0.0467, +0.1989]
- evidence_sufficiency_at_termination: +0.0256 [+0.0089, +0.0433]
- correct_stop_rate: +0.0967 [+0.0711, +0.1233]
- recoverable_premature_stop_rate: -0.0256 [-0.0433, -0.0089]

These intervals are development evidence. Model and threshold selection also used development data.
A confidence interval that excludes zero is treated as statistically supported on this split, not as sealed-test confirmation.

## 11. Runtime analysis

| Component | Mean ms | Median ms | p95 ms |
|---|---:|---:|---:|
| LR-A | 0.163 | 0.162 | 0.171 |
| LR-AB | 0.168 | 0.164 | 0.173 |
| DT-A | 0.107 | 0.107 | 0.112 |
| DT-AB | 0.106 | 0.106 | 0.110 |
| GB-AB | 2.725 | 2.640 | 4.103 |
| rule_dual | 0.003 | 0.003 | 0.003 |
| stream_b_feature_extraction_per_step | 12.815 | 12.353 | 15.349 |

Cached JEV loading time is not treated as JEV inference latency.
End-to-end retrieval and JEV latency will be measured after live integration.
The controller does not introduce another language model.

## 12. Final controller selection

Scenario: **C**.

No dual-stream controller demonstrated a meaningful reliability-efficiency advantage over equivalent JEV-only controllers. Dual-stream logistic regression did not reduce premature stops. The dual-stream tree lowered premature stops at the 20% operating point only by retrieving longer; at matched retrieval cost it was not more reliable than the JEV-only tree. The strongest dual-stream candidate is retained as the proposed research configuration, and learned JEV-only logistic regression is retained as the reference and default demonstration policy.

- Proposed controller: `rule_dual_strategy3_adaptive`
- JEV-only reference: `LR-A`
- Default demonstration policy: `jev_only_baseline`

The first automated freeze treated a premature-stop reduction obtained with extra retrieval as a Stream B improvement.
Matched-cost evaluation showed that this selection logic was defective. The freeze was corrected from the saved Step 7.1 evidence without retraining and without using the sealed test.

Corrected freeze bootstrap comparisons:

**proposed_dual_minus_LR-A**

- premature_stop_rate: -0.0033 [-0.0133, +0.0078]
- avg_retrieval_steps: +0.0467 [+0.0011, +0.0967]
- evidence_sufficiency_at_termination: +0.0044 [-0.0044, +0.0133]
- correct_stop_rate: +0.0078 [-0.0089, +0.0234]
- recoverable_premature_stop_rate: -0.0044 [-0.0133, +0.0044]

**DT-AB_minus_LR-A**

- premature_stop_rate: -0.0189 [-0.0367, -0.0022]
- avg_retrieval_steps: +0.2133 [+0.1333, +0.2922]
- evidence_sufficiency_at_termination: +0.0356 [+0.0211, +0.0522]
- correct_stop_rate: +0.0967 [+0.0722, +0.1222]
- recoverable_premature_stop_rate: -0.0356 [-0.0522, -0.0211]

## 13. Final architecture freeze

Frozen artifacts:

- `outputs/expanded/final_controller/final_controller_config.json`
- `outputs/expanded/final_controller/proposed_dual_stream/`
- `outputs/expanded/final_controller/jev_only_baseline/`
- `outputs/expanded/final_controller/model_selection_report.md`

Default policy `jev_only_baseline` and both named policies can be loaded through `src/controller_inference.py::predict_stop`.
Inference requires only runtime retrieval state, JEV score, selected Stream B features, step index, history, and the retrieval budget.
Budget exhaustion and retrieval failure remain distinct from a controller STOP.

## 14. Limitations and threats to validity

- Labels measure annotated supporting-sentence coverage, not answer accuracy.
- Offline replay cannot change later retrieval after a STOP.
- About 27% of validation trajectories never collect complete supporting evidence within six steps.
- Validation was used for threshold selection, rule selection, and final comparison.
- Tree hyperparameters were chosen on training CV, but the reported operating points still depend on validation thresholds.
- Ranking-degraded retrieval remains a development stress condition, not a claim about unseen environments.
- Stream B features are supporting signals. Entity counts, titles, keyword coverage, and BM25 ratios do not prove sufficiency.
- The sealed fresh test remains unused.

## 15. Step 8 integration requirements

Step 8 can load both frozen policies and call `predict_stop(retrieval_state, controller_config)`.
Live integration still needs iterative retrieval orchestration, answer generation, citations, and a demonstration UI.
The live loop must compute Stream B features from the current prefix only, keep gold labels out of the controller, and record termination reasons separately from sufficiency decisions.

## Research conclusions

These are development findings. Independent evaluation remains reserved for the sealed test.

1. Stream B did not reduce premature stopping beyond an equivalent JEV-only controller at matched retrieval cost. Dual-stream logistic regression remained at about 19.9% premature stops versus 19.3% for JEV-only logistic regression. The dual-stream tree reached 17.4% premature stops at 3.940 steps, but the JEV-only tree reached 16.7% at 3.880 steps and 15.9% at 3.969 steps.
2. The Step 7 tree result was caused mainly by nonlinear architecture interacting with a more conservative operating point and extra retrieval, not by Stream B alone. An equivalent JEV-only tree, after grouped hyperparameter selection, matched JEV-only logistic regression at 19.3% premature stops and 3.727 steps.
3. The proposed dual-stream research controller did not improve reliability at equivalent retrieval cost. At about 4.0 steps, JEV-only controllers had lower premature-stop rates than DT-AB.
4. The proposed controller did not reduce retrieval cost at equivalent reliability. At the 20% constraint, LR-A used 3.727 steps and the proposed adaptive dual-stream rule used 3.773 steps.
5. Ranking-degraded retrieval remained the most challenging condition for the learned JEV-only and dual-stream classifiers. Distractor retrieval remained the hardest condition for termination sufficiency.
6. Rule-based stopping was competitive with learned stopping, but the competitive rules were mostly JEV thresholds and JEV safeguards. Dual-stream rules that reduced premature stops usually did so by retrieving longer.
7. Stream B feature extraction cost about 12.4 ms median per retrieval step. Controller inference itself was below 0.2 ms for logistic regression and trees, about 2.6 ms for gradient boosting, and about 0.003 ms for the rule controller.
8. The final RAG system should integrate the frozen learned JEV-only logistic regression as the default demonstration policy, while keeping the frozen dual-stream research controller selectable for the later sealed-test comparison.
9. Remaining limitations include supporting-fact labels rather than answer accuracy, offline replay, 27.3% never-sufficient validation trajectories, validation reuse for threshold and rule selection, and no sealed-test evaluation yet.

## 16. Readiness for Step 8

- The final controller architecture has been frozen.
- Both the proposed dual-stream policy and the JEV-only baseline can be loaded for inference.
- The sealed test set remains untouched.
- Live retrieval integration can proceed.
- Step 8 must compute Stream B features from the current prefix, keep gold labels out of the controller, distinguish budget exhaustion from controller STOP, and measure live JEV and retrieval latency.

