# Step 7 — Dual-Stream Controller Training, Dataset Size Experiments and Threshold Selection

This report records development-set controller training and sequential validation.
It does not evaluate the sealed 500-question fresh test, and it does not measure answer accuracy.

## 1. Implementation summary

Step 7 trained stopping controllers on the expanded training split and selected thresholds on the 300-question validation split.
The implementation reuses Step 6 feature tables, cached JEV scores, supporting-fact coverage labels, and the incremental Stream B extractor.

Files created:

- `data/expanded/step7_controller_config.yaml`
- `src/controller_features.py`
- `src/controller_dataset.py`
- `src/controller_model.py`
- `src/controller_eval.py`
- `scripts/run_step7_controller_experiments.py`
- `scripts/write_step7_controller_report.py`
- `tests/test_step7_controller.py`
- `outputs/expanded/step7_controller/`
- `reports/step7_controller_training_report.md`

Historical prototype controllers, Step 6 reports, and earlier trajectory caches were not overwritten.
The sealed fresh-test file was not opened.

Inspection findings recorded before training:

- Step 6 feature tables store analysis labels on the same row as runtime features. Controller inputs are taken only from jev_score and stream_b fields.
- Some trajectories contain fewer than six retrieval states because the closed corpus can be exhausted.
- Historical prototype evaluation used a different split, MiniLM/JEV caches, and F1-based threshold selection.
- prototype_doc_overlap_ratio remains constant because retrieved sentence IDs are excluded from later retrieval.

## 2. Training dataset verification

| Split | Questions | Trajectories | States | STOP states | CONTINUE states |
|---|---:|---:|---:|---:|---:|
| Training | 1000 | 3000 | 17986 | 9089 | 8897 |
| Validation | 300 | 900 | 5390 | 2700 | 2690 |

Each question contributes one trajectory under each of `normal`, `distractor`, and `ranking_degraded`.
All states from one question remain in the same split. Split-manifest overlaps were zero.
Label alignment against `labels.jsonl` checked 23376 states with 0 mismatches.

Training class distribution by retrieval condition:

| Condition | States | STOP rate |
|---|---:|---:|
| distractor | 6000 | 49.3% |
| normal | 5993 | 56.7% |
| ranking_degraded | 5993 | 45.6% |

Training class distribution by retrieval step:

| Step | States | STOP rate |
|---|---:|---:|
| 0 | 3000 | 16.4% |
| 1 | 3000 | 38.4% |
| 2 | 3000 | 50.0% |
| 3 | 2998 | 59.9% |
| 4 | 2996 | 66.3% |
| 5 | 2992 | 72.3% |

Training trajectories that never reached complete supporting-fact coverage: 830.
Validation trajectories that never reached complete supporting-fact coverage: 246 of 900.
Most trajectories used the full six-step budget. Training length counts: {'3': 2, '4': 2, '5': 4, '6': 2992}.
Questions with longer trajectories produce more state rows. Training therefore used question-equal sample weights together with balanced class weights.
Selected controller features had no missing or non-finite values on the training split.

Leakage controls:

- Controller inputs are JEV scores and runtime Stream B features only.
- Supporting-fact labels are used only as training targets and evaluation outcomes.
- Median imputation and standard scaling are fitted on the training subset only.
- Thresholds are selected from sequential validation stopping outcomes.
- The sealed fresh test was not used for feature selection, training, threshold selection, or evaluation.

## 3. Feature selection

Step 6 recommended a compact Stream B set after diagnostic analysis:

- `entity_accum_unique_count`
- `n_unique_titles`
- `question_keyword_coverage`
- `bm25_mean_ratio_to_first`

Those features were retained as the proposed dual-stream inputs because they were the Step 6 compact set, remained computable from the current retrieval prefix, and did not use gold annotations.
`retrieval_step` was kept as a separate progress baseline rather than as a Stream B feature.
Constant sentence-overlap features and prototype overlap aliases were excluded.
spaCy `en_core_web_sm` remains required because accumulated entity counts and question-keyword coverage use the same linguistic cache as Step 6. Step 6 measured mean extraction at about 13 ms per step.
The live-compatible extractor is `src/controller_features.py::ControllerStreamBExtractor`.

Targeted ablations later showed that adding these features improved state-level ranking, but sequential premature-stop rates after reliability-first thresholding did not improve over JEV alone.

## 4. Controller training

Primary model: L2-regularised logistic regression with `C=1.0`, `class_weight=balanced`, question-equal sample weights, training-only median imputation, and training-only standard scaling.
A shallow decision tree with `max_depth=3` was trained as a limited alternative on the dual-stream inputs.
Random seed 42 was used for the full-data fits. Dataset-size experiments used seeds 42, 43, and 44.

| Configuration | Inputs | Role |
|---|---|---|
| Raw JEV threshold | JEV score | Unlearned Stream A baseline |
| Learned JEV-only | JEV score | Controlled Stream A baseline |
| JEV + step | JEV score and retrieval step | Simple progress signal |
| JEV + selected Stream B | JEV plus four Stream B features | Proposed dual-stream controller |
| Stream B only | Four Stream B features | Independent diagnostic value |
| Prototype features retrained | JEV plus historical Stream B features | Expanded-data comparison, not a historical reproduction |
| JEV + entity/title | JEV plus entity accumulation and unique titles | Ablation |
| JEV + relevance | JEV plus keyword coverage and BM25 ratio | Ablation |
| Dual-stream tree | Same inputs as the proposed dual-stream model | Shallow nonlinear alternative |

The historical prototype was trained on a different split with F1-based threshold selection. Its original saved results remain in `outputs/jev_eval/` and are not treated as Step 7 validation results.

## 5. Dataset size experiment results

Nested question subsets of 100, 200, 400, 600, 800, and 1,000 training questions were sampled with three seeds. All condition-specific trajectories of a selected question were included. Every fit was evaluated on the same 300 validation questions.

| Training questions | Model | Premature-stop rate | Correct-stop rate | Avg steps | ROC-AUC |
|---:|---|---:|---:|---:|---:|
| 100 | jev_only_learned | 19.3% ± 0.0% | 43.0% ± 0.0% | 3.727 ± 0.000 | 0.8603 |
| 100 | jev_plus_stream_b | 19.8% ± 0.1% | 55.6% ± 2.2% | 3.953 ± 0.098 | 0.8817 |
| 200 | jev_only_learned | 19.3% ± 0.0% | 43.0% ± 0.0% | 3.727 ± 0.000 | 0.8603 |
| 200 | jev_plus_stream_b | 19.5% ± 0.2% | 54.2% ± 1.1% | 3.862 ± 0.035 | 0.8826 |
| 400 | jev_only_learned | 19.3% ± 0.0% | 43.0% ± 0.0% | 3.727 ± 0.000 | 0.8603 |
| 400 | jev_plus_stream_b | 19.5% ± 0.3% | 53.8% ± 0.8% | 3.853 ± 0.060 | 0.8825 |
| 600 | jev_only_learned | 19.3% ± 0.0% | 43.0% ± 0.0% | 3.727 ± 0.000 | 0.8603 |
| 600 | jev_plus_stream_b | 19.8% ± 0.1% | 53.5% ± 0.3% | 3.821 ± 0.018 | 0.8834 |
| 800 | jev_only_learned | 19.3% ± 0.0% | 43.0% ± 0.0% | 3.727 ± 0.000 | 0.8603 |
| 800 | jev_plus_stream_b | 19.9% ± 0.1% | 53.5% ± 0.2% | 3.818 ± 0.005 | 0.8828 |
| 1000 | jev_only_learned | 19.3% ± 0.0% | 43.0% ± 0.0% | 3.727 ± 0.000 | 0.8603 |
| 1000 | jev_plus_stream_b | 19.9% ± 0.0% | 53.4% ± 0.0% | 3.814 ± 0.000 | 0.8830 |

The learned JEV-only controller produced the same sequential validation metrics at every training size. Increasing the training set from 100 to 1,000 questions did not change its premature-stop rate, correct-stop rate, or average retrieval steps.
The dual-stream controller also plateaued quickly. Mean premature-stop rate stayed between 19.5% and 19.9%. Average retrieval steps fell from about 3.95 at 100 questions to about 3.81 at 1,000 questions, while remaining higher than the JEV-only controller.
Additional training questions did not make the dual-stream controller more reliable than JEV alone, and they did not produce a late improvement after 400 questions.

Learning-curve plots:

- `outputs/expanded/step7_controller/plots/premature_stop_rate_learning_curve.png`
- `outputs/expanded/step7_controller/plots/correct_stop_rate_learning_curve.png`
- `outputs/expanded/step7_controller/plots/avg_retrieval_steps_learning_curve.png`

## 6. Threshold selection

The reliability target was frozen before the threshold sweeps: premature-stop rate ≤ 20.0% of all validation trajectories.
For each candidate threshold, the controller was replayed sequentially. The first STOP ended the trajectory. A later correct prediction after an earlier incorrect STOP was not counted as success.
Among thresholds meeting the reliability constraint, the procedure chose the threshold with the fewest average retrieval steps. If no threshold qualified, the fallback was the lowest premature-stop rate, then the fewest steps.

| Model | Selected threshold | Constraint met | Premature-stop rate | Avg steps |
|---|---:|---|---:|---:|
| raw_jev_threshold | 0.76 | True | 19.3% | 3.727 |
| jev_only_learned | 0.64 | True | 19.3% | 3.727 |
| jev_plus_step | 0.59 | True | 20.0% | 3.841 |
| jev_plus_stream_b | 0.58 | True | 19.9% | 3.814 |
| stream_b_only | 0.69 | True | 19.0% | 5.220 |
| prototype_retrained | 0.59 | True | 19.9% | 3.837 |
| jev_plus_entity | 0.58 | True | 19.7% | 3.817 |
| jev_plus_relevance | 0.61 | True | 19.8% | 3.726 |
| jev_plus_stream_b_plus_step | 0.59 | True | 19.8% | 3.858 |
| dual_stream_tree | 0.70 | True | 12.2% | 4.212 |

The selected development controller is `jev_only_learned` with threshold 0.64.
On validation trajectories it reached premature-stop rate 19.3% and average retrieval steps 3.727.
Threshold plots:

- `outputs/expanded/step7_controller/plots/threshold_vs_premature_stop_rate.png`
- `outputs/expanded/step7_controller/plots/threshold_vs_avg_retrieval_steps.png`

## 7. Comparative results

All comparisons below use the same 900 validation trajectories and the same reliability-first threshold rule.

| Model | Premature-stop | Correct-stop | Sufficiency at end | Avg steps | Extra steps | Budget exhaustion | ROC-AUC | STOP F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw_jev_threshold | 19.3% | 43.0% | 61.1% | 3.727 | 0.716 | 37.2% | 0.8603 | 0.762 |
| jev_only_learned | 19.3% | 43.0% | 61.1% | 3.727 | 0.716 | 37.2% | 0.8603 | 0.762 |
| jev_plus_step | 20.0% | 55.6% | 64.1% | 3.841 | 0.771 | 24.1% | 0.8755 | 0.796 |
| jev_plus_stream_b | 19.9% | 53.4% | 63.3% | 3.814 | 0.734 | 26.4% | 0.8830 | 0.800 |
| stream_b_only | 19.0% | 48.9% | 68.7% | 5.220 | 2.344 | 31.9% | 0.7535 | 0.492 |
| prototype_retrained | 19.9% | 55.8% | 64.1% | 3.837 | 0.763 | 24.3% | 0.8766 | 0.797 |
| jev_plus_entity | 19.7% | 53.8% | 63.6% | 3.817 | 0.754 | 26.3% | 0.8807 | 0.795 |
| jev_plus_relevance | 19.8% | 46.6% | 61.4% | 3.726 | 0.679 | 33.2% | 0.8691 | 0.782 |
| jev_plus_stream_b_plus_step | 19.8% | 55.0% | 64.0% | 3.858 | 0.769 | 24.9% | 0.8816 | 0.797 |
| dual_stream_tree | 12.2% | 36.2% | 66.0% | 4.212 | 1.138 | 51.1% | 0.8639 | 0.691 |

Fixed-budget retrieval used 5.989 steps and ended with complete supporting evidence on 72.7% of trajectories.
The earliest-sufficient oracle used 3.716 steps. Never-sufficient trajectories were not assigned a fake oracle stop.

Learned JEV-only versus proposed dual-stream:

- Premature-stop rate: JEV-only 19.3%, dual-stream 19.9%.
- Correct-stop rate: JEV-only 43.0%, dual-stream 53.4%.
- Evidence sufficiency at termination: JEV-only 61.1%, dual-stream 63.3%.
- Average retrieval steps: JEV-only 3.727, dual-stream 3.814.

Question-grouped bootstrap, dual-stream minus JEV-only:

- Premature-stop rate delta 0.0056, 95% CI [-0.0156, 0.0267].
- Average retrieval steps delta 0.0878, 95% CI [0.0211, 0.1478].
- Sufficiency-at-termination delta 0.0222, 95% CI [0.0067, 0.0378].

The dual-stream controller improved state-level ROC-AUC and issued more correct STOP decisions, but it did not reduce premature stopping. The premature-stop difference is small and the bootstrap interval includes zero. The dual-stream controller used more retrieval steps, and that efficiency difference is more stable.
The learned JEV-only controller produced the same sequential outcomes as the raw JEV threshold after reliability-first thresholding.
Stream B alone met the premature-stop constraint only by retrieving much longer, which shows diagnostic signal without useful stopping efficiency.

## 8. Robustness analysis

Each condition contains 300 validation trajectories from the same 300 questions. Condition rows are paired perturbations, not independent questions.

| Model | Condition | Premature-stop | Correct-stop | Sufficiency at end | Avg steps | Extra steps | Budget exhaustion |
|---|---|---:|---:|---:|---:|---:|---:|
| jev_only_learned | normal | 19.3% | 47.0% | 66.0% | 3.373 | 0.735 | 33.0% |
| jev_only_learned | distractor | 18.0% | 40.7% | 56.0% | 3.830 | 0.718 | 41.3% |
| jev_only_learned | ranking_degraded | 20.7% | 41.3% | 61.3% | 3.977 | 0.692 | 37.3% |
| jev_plus_stream_b | normal | 17.7% | 58.0% | 69.7% | 3.547 | 0.824 | 24.0% |
| jev_plus_stream_b | distractor | 20.0% | 49.7% | 57.0% | 3.893 | 0.713 | 30.3% |
| jev_plus_stream_b | ranking_degraded | 22.0% | 52.7% | 63.3% | 4.003 | 0.656 | 25.0% |

Ranking-degraded retrieval was the most challenging condition for both controllers: it had the highest premature-stop rate and the highest average retrieval steps.
On normal retrieval, the dual-stream controller had a slightly lower premature-stop rate than JEV-only. On distractor and ranking-degraded retrieval, its premature-stop rate was higher.
A model trained on all three conditions therefore did not produce a uniform robustness gain from Stream B.
The dual-stream controller traded a small increase in termination sufficiency for additional retrieval cost, without reducing aggregate premature stops.

Condition comparison plot: `outputs/expanded/step7_controller/plots/jev_vs_dual_stream_by_condition.png`.

## 9. Limitations

- Labels measure annotated supporting-sentence coverage, not answer correctness.
- Offline replay cannot change later retrieval after a STOP.
- 27.3% of validation trajectories never collected complete supporting evidence within the six-step budget. No stopping controller can recover those cases.
- Meeting a 20% premature-stop constraint required conservative thresholds. Both main controllers therefore left recoverable evidence unused relative to the fixed-budget baseline.
- Ranking-degraded premature-stop rates remained above 20% even when the aggregate validation rate met the constraint.
- Validation was used for threshold selection, ablation comparison, and development model selection. These results are development evidence, not independent test evidence.
- The shallow tree reduced premature stops by continuing more often. That is a reliability-efficiency trade-off, not evidence that Stream B solved premature stopping.
- spaCy entity extraction remains imperfect on HotpotQA titles.
- The sealed fresh test was not evaluated.

## 10. Recommendation for Step 8

The development controller selected for live integration is `jev_only_learned`, trained on 1000 questions, with threshold 0.64.
Among models meeting the frozen premature-stop constraint, the selected controller is a model whose average retrieval steps are within 0.05 of the most efficient qualifying model, with premature-stop rate used as the next criterion. The learned JEV-only controller is retained when it matches the raw JEV threshold on sequential outcomes. The shallow tree reduces premature stops but is not selected because it requires substantially more retrieval.
JEV-only sequential metrics were unchanged from 100 through 1,000 training questions. The saved controller uses all 1,000 training questions because the larger fit is equivalent and does not rely on one 100-question subset.

Saved artifacts:

- Selected controller: `outputs/expanded/step7_controller/models/selected_development/`
- Learned JEV-only baseline: `outputs/expanded/step7_controller/models/jev_only_learned/`
- Dual-stream candidate: `outputs/expanded/step7_controller/models/jev_plus_stream_b/`
- Inference entry point: `src/controller_model.py::predict_stop`

The selected controller is ready for offline-to-live interface integration: it can be loaded in a fresh process and returns a STOP probability, decision, threshold, and diagnostic feature values without labels or future retrieval results.
Step 8 still needs live iterative retrieval orchestration, answer generation, citations, and a demonstration UI. The dual-stream candidate should remain available for the later sealed-test comparison, but the current validation evidence does not support replacing the JEV-only controller with Stream B for premature-stop reduction.

## Research conclusions

1. Adding Stream B did not reduce premature stopping beyond JEV alone under the frozen reliability-first validation protocol.
2. Increasing the training dataset from 100 to 1,000 questions did not improve sequential JEV-only performance and produced only small dual-stream changes that plateaued early.
3. Conservative thresholds reduced premature stops relative to a 0.50 default, at the cost of more missed stopping opportunities and lower termination sufficiency than full-budget retrieval.
4. Ranking-degraded retrieval was the most challenging condition.
5. The selected JEV-only controller is ready for live retrieval integration as a development artifact. The dual-stream research hypothesis remains unresolved on the sealed test and is not supported by the current validation comparison for premature-stop reduction.

