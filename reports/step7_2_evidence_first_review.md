# Step 7.2 — Evidence Sufficiency-First Controller Review

This report is a retrospective development analysis of the existing Step 7 and Step 7.1 controller experiments.
Validation outcomes from those steps were already known before this review.
The sealed 500-question fresh test was not loaded, scored, or used for selection.
Original Step 7, Step 7.1, and frozen-controller artifacts were preserved.
The Step 7.1 frozen controller was not overwritten and was not replaced.

The revised priorities and acceptable trade-offs were recorded in `data/expanded/step7_2_evidence_first_config.yaml` before the Step 7.2 comparison tables were generated.

## 1. Motivation

A senior review raised a research concern: collecting enough supporting evidence for a multi-hop question should have higher priority than reducing retrieval steps.
Step 7.1 had selected controllers with this rule:

> Among configurations satisfying a premature-stop rate of 20% or less, select the configuration with the lowest average retrieval steps.

That rule can keep a cheap operating point even when a more conservative existing threshold would collect more complete supporting evidence.
Step 7.2 re-evaluates the saved controllers with evidence sufficiency as the primary objective and efficiency as the fourth objective.

This review does not retrain JEV, expand the dataset, restart Stream B feature engineering, introduce new controller architectures, or run another large hyperparameter search.
Saved models, rule configurations, retrieval trajectories, and JEV caches were reused.
Additional evidence metrics were calculated from existing validation trajectories and replayed stopping decisions.

## 2. Implementation summary

Files created:

- `data/expanded/step7_2_evidence_first_config.yaml`
- `src/controller_evidence.py`
- `scripts/run_step7_2_evidence_first_analysis.py`
- `tests/test_step7_2_evidence_first.py`
- `outputs/expanded/step7_2_evidence_first/`
- `reports/step7_2_evidence_first_review.md`

Gold supporting facts were used only after a stopping decision was simulated.
They were not used as runtime controller inputs.
The live controller still does not receive the experimental condition label.

## 3. Dataset and artifact verification

| Check | Result |
|---|---|
| Training questions | 1,000 |
| Validation questions | 300 |
| Validation trajectories | 900 |
| Split overlap | 0 |
| Label alignment mismatches | 0 |
| Coverage decreases on later states | 0 |
| Sealed fresh test loaded | False |
| Step 7.1 table reproduced after rounding | True |

The Step 7.1 validation table was reproduced from the saved models:

| Controller | Premature STOP | Correct STOP | Complete evidence | Average steps |
|---|---:|---:|---:|---:|
| JEV-only logistic regression | 19.3% | 43.0% | 61.1% | 3.727 |
| JEV + step logistic regression | 20.0% | 55.6% | 64.1% | 3.841 |
| Dual-stream logistic regression | 19.9% | 53.4% | 63.3% | 3.814 |
| Stream B-only logistic regression | 19.0% | 48.9% | 68.7% | 5.220 |
| JEV-only decision tree | 19.3% | 43.0% | 61.1% | 3.727 |
| Dual-stream decision tree | 17.4% | 52.7% | 64.7% | 3.940 |
| Stream B-only decision tree | 13.2% | 35.6% | 70.1% | 5.450 |
| Full six-step retrieval | n/a | n/a | 72.7% | 5.989 |

246 of 900 validation trajectories never reached complete supporting evidence within six steps.
That is the previously reported 27.3% retrieval ceiling gap.
654 trajectories are recoverable: full-budget retrieval eventually collects every required supporting fact.

Full-budget complete-evidence ceilings by condition:

- normal: 79.3%
- ranking-degraded: 73.7%
- distractor: 65.0%

## 4. Revised priorities

1. Primary: collect all required supporting evidence wherever the current retrieval process can find it.
2. Secondary: avoid STOP decisions while required evidence is still missing.
3. Third: keep evidence collection reliable under normal, distractor, and ranking-degraded retrieval.
4. Fourth: avoid unnecessary retrieval after sufficient evidence has been collected.

Acceptable trade-off recorded before the new tables:

- A gain of at least 1.0 percentage point in complete-evidence termination or preservation can justify extra retrieval.
- A controller that rarely issues STOP is not treated as an adaptive success merely because it approaches the full-budget ceiling.
- Preservation targets of 90%, 95%, and 98% are sensitivity analyses, not guaranteed requirements.

## 5. Metric definitions

- **Complete evidence at termination:** percentage of trajectories ending with every required gold supporting fact collected, including controller STOP, budget exhaustion, and environment exhaustion.
- **Supporting-fact recall:** mean of retrieved required supporting facts divided by required supporting facts.
- **Supporting-fact precision:** annotated supporting-fact sentences divided by unique retrieved sentences. HotpotQA annotations may omit genuinely useful sentences, so a non-annotated sentence is not automatically irrelevant.
- **Missing supporting facts:** mean number of required facts still missing at termination.
- **Insufficient-evidence termination:** percentage of trajectories ending without complete evidence, including premature STOP and insufficient-evidence budget exhaustion.
- **Achievable evidence preservation:** trajectories ending with complete evidence among recoverable trajectories, divided by the 654 recoverable trajectories.
- **Recoverable premature STOP:** controller STOP while evidence is incomplete, on a trajectory that later reaches complete evidence within six steps.

These metrics measure supporting-fact coverage. They do not measure answer accuracy.

## 6. Previous selection problem

The previous rule did place too much importance on reducing retrieval steps.

Frozen JEV-only logistic regression at threshold 0.64 ended with complete evidence on 61.1% of trajectories and preserved 84.1% of achievable complete-evidence outcomes.
It issued 174 premature stops, of which 104 were recoverable.
The frozen adaptive dual-stream rule was similar: 61.6% complete evidence and 84.7% preservation.

Full-budget retrieval reaches 72.7% complete evidence.
The frozen controllers therefore left about 11.6 percentage points of achievable complete evidence uncollected.
The earliest sufficient-step oracle also reaches 72.7%, but at 3.716 average steps.
The gap between the frozen controllers and the oracle is a stopping problem on recoverable trajectories.
The remaining 27.3% is a retrieval problem: the current six-step process never finds the missing facts.

## 7. Evidence collection at the Step 7.1 operating points

| Controller | Complete evidence | Supporting-fact recall | Achievable evidence preserved | Premature STOP | Recoverable premature STOP | Average steps |
|---|---:|---:|---:|---:|---:|---:|
| LR-A, threshold 0.64 | 61.1% | 0.819 | 84.1% | 19.3% | 11.6% | 3.727 |
| LR-A-Step, threshold 0.59 | 64.1% | 0.834 | 88.2% | 20.0% | 8.6% | 3.841 |
| LR-AB, threshold 0.58 | 63.3% | 0.830 | 87.2% | 19.9% | 9.3% | 3.814 |
| DT-A, threshold 0.60 | 61.1% | 0.819 | 84.1% | 19.3% | 11.6% | 3.727 |
| DT-AB, threshold 0.56 | 64.7% | 0.837 | 89.0% | 17.4% | 8.0% | 3.940 |
| GB-A | 60.6% | 0.815 | 83.3% | 20.0% | 12.1% | 3.689 |
| GB-AB | 63.1% | 0.829 | 86.9% | 19.4% | 9.6% | 3.812 |
| Frozen adaptive dual rule | 61.6% | 0.820 | 84.7% | 19.0% | 11.1% | 3.773 |
| Fixed 5 steps | 66.0% | 0.842 | 90.8% | n/a | n/a | 4.993 |
| Full six-step budget | 72.7% | 0.877 | 100.0% | n/a | n/a | 5.989 |
| Earliest sufficient-step oracle | 72.7% | 0.877 | 100.0% | n/a | n/a | 3.716 |

Mean missing supporting facts:

- LR-A: 0.470
- LR-AB: 0.439
- DT-AB: 0.423
- Frozen adaptive dual rule: 0.466
- Full budget: 0.332

Supporting-fact precision falls as controllers retrieve longer, because later steps add many non-annotated sentences.
LR-A precision is 0.272. Full-budget precision is 0.117.
Precision is therefore a weak reliability metric on this dataset.

On frozen LR-A, supporting-fact recall was 1.00 on 61.1% of trajectories, 0.50 on 20.3%, and 0.00 on 1.4%.
Incomplete trajectories are not all equally incomplete.

## 8. Recoverable versus unrecoverable failures

Of the 174 frozen LR-A premature stops:

- 104 were recoverable.
- 70 occurred on trajectories that never became sufficient.

The 104 recoverable premature stops are exactly the recoverable complete-evidence losses: 654 recoverable trajectories minus 550 complete-evidence endings.
A stopping controller can still improve those 104 cases by continuing retrieval.
It cannot repair the 246 trajectories that never collect complete evidence within six steps.

The main limitation is therefore a combination of premature stopping and retrieval failure.
About 11.6 percentage points of complete-evidence loss are recoverable by better stopping.
About 27.3 percentage points remain after full-budget retrieval.

## 9. Evidence-first comparison

### Experiment A — maximum evidence sufficiency

The highest complete-evidence rate is the full-budget ceiling, 72.7%.
The deployable oracle is not available at runtime.

Maximising complete evidence among points that still sit below the rarely-stop cutoff selected near-budget retrieval.
Examples:

- LR-A at threshold 0.83: 69.9% complete evidence, 4.964 steps
- LR-AB at threshold 0.86: 71.9% complete evidence, 5.438 steps
- GB-AB at threshold 0.87: 72.2% complete evidence, 5.471 steps

Those points collect more evidence mainly by continuing retrieval.
They were not selected as the practical recommendation.

### Experiment B — preserve most achievable evidence

| Target | Feasibility | Cheapest existing adaptive point |
|---|---|---|
| 90% preservation | Feasible for the main controllers | LR-A-Step, 4.058 steps, 65.6% complete evidence |
| 95% preservation | Feasible for the main learned controllers and several JEV safeguards | consecutive JEV 0.85, 4.681 steps, 69.3% complete evidence |
| 98% preservation | Feasible for some controllers, often only by rarely stopping | GB-AB threshold 0.84, 5.136 steps, 71.2% complete evidence |

The frozen adaptive dual-stream rule cannot reach 95% preservation.
Its best existing adaptive variant reaches 90.7%.

At the 95% target:

| Controller | Operating point | Complete evidence | Preservation | Premature STOP | Recoverable premature STOP | Average steps |
|---|---|---:|---:|---:|---:|---:|
| Consecutive JEV rule | 0.85 for 2 steps | 69.3% | 95.4% | 8.2% | 3.3% | 4.681 |
| LR-A | 0.82 | 69.2% | 95.3% | 6.9% | 3.4% | 4.758 |
| LR-AB | 0.78 | 69.3% | 95.4% | 10.3% | 3.3% | 4.760 |
| GB-AB | 0.78 | 69.4% | 95.6% | 9.1% | 3.2% | 4.727 |
| DT-AB | 0.82 | 69.7% | 95.9% | 7.1% | 3.0% | 4.854 |

A stopping controller can approach the full-budget ceiling without retrieving to step 6 on nearly every question.
The cost is about one extra retrieval step relative to the frozen 3.73-step operating points.

### Experiment C — equal evidence sufficiency

Matches used a 1.0 percentage-point tolerance.

At about 65% complete evidence:

- LR-A: 4.096 steps, 13.9% premature STOP
- LR-AB: 3.968 steps, 17.6% premature STOP
- LR-A-Step: 3.994 steps, 17.8% premature STOP
- DT-AB: 3.940 steps, 17.4% premature STOP

At about 70% complete evidence, the learned controllers all need about 4.86 to 4.99 steps.
Stream B does not create a large unique reduction in retrieval cost at equal evidence sufficiency.
JEV-plus-step is usually as cheap as dual-stream logistic regression.

### Experiment D — equal retrieval cost

| Cost | LR-A evidence | LR-AB evidence | LR-A-Step evidence | DT-A evidence | DT-AB evidence |
|---|---:|---:|---:|---:|---:|
| 3.5 steps | 58.6% | 60.0% | 60.2% | 57.9% | 60.3% |
| 4.0 steps | 63.9% | 65.1% | 65.2% | 63.6% | 64.7% |
| 4.5 steps | 67.8% | 68.4% | 66.9% | 67.8% | 67.6% |
| 5.0 steps | 69.9% | 70.0% | 69.8% | 69.9% | 70.2% |

At 3.5 and 4.0 steps, dual-stream controllers collect about 1 to 2 percentage points more complete evidence than equivalent JEV-only controllers.
JEV-plus-step matches that gain.
At 4.5 and 5.0 steps, the dual-stream advantage shrinks below the 1.0 percentage-point margin or disappears.

### Experiment E — additional retrieval versus additional evidence

Relative to frozen LR-A:

- Frozen adaptive dual rule: +0.047 steps, +0.4 percentage points complete evidence. The evidence interval includes zero.
- DT-AB at the Step 7.1 point: +0.213 steps, +3.6 percentage points complete evidence.
- LR-A at threshold 0.82: +1.031 steps, +8.1 percentage points complete evidence.
- Full-budget retrieval: +2.262 steps, +11.6 percentage points complete evidence.

The extra step on the conservative JEV-only point is justified under the revised priorities because it recovers a large share of the evidence that the previous rule left behind.
The frozen dual-stream rule does not provide that recovery.

## 10. Changing retrieval conditions

The same global operating point was used in every condition.

Frozen LR-A complete evidence:

- normal: 66.0%, preservation 83.2%, ceiling 79.3%
- ranking-degraded: 61.3%, preservation 83.3%, ceiling 73.7%
- distractor: 56.0%, preservation 86.2%, ceiling 65.0%

Distractor retrieval remains the hardest condition for termination sufficiency.
Normal retrieval has the highest ceiling, but frozen LR-A still preserves only 83.2% of the evidence that normal retrieval can find.

At the 95% preservation points, worst-condition complete evidence is about 62.3% to 62.7%, against a distractor ceiling of 65.0%.
Stream B does not uniquely repair distractor or ranking-degraded retrieval.
Conservative JEV-only stopping recovers most of the same achievable evidence.

No controller was given the condition label.
The three development conditions do not establish generalization to unseen retrieval environments.

## 11. Stream B contribution

Equivalent architecture comparisons at the Step 7.1 operating points:

- LR-AB minus LR-A complete evidence: +2.2 percentage points, 95% CI [+0.7, +3.9], with +0.088 steps.
- DT-AB minus DT-A complete evidence: +3.6 percentage points, 95% CI [+2.1, +5.2], with +0.213 steps.
- GB-AB minus GB-A complete evidence: +2.6 percentage points, 95% CI [+0.9, +4.3], with +0.123 steps.
- LR-AB minus LR-A-Step complete evidence: -0.8 percentage points, 95% CI [-2.2, +0.6].

These intervals are exploratory development findings.

Stream B sometimes improves complete evidence relative to a cheaper JEV-only point.
The same improvement is usually available from JEV-plus-step or from raising the JEV threshold.
At matched 95% preservation, LR-AB and consecutive JEV both reach 69.3% complete evidence.
LR-AB uses 4.760 steps and has a higher premature-stop rate, 10.3% versus 8.2%.

Stream B feature extraction remains about 12.4 ms median per retrieval step.
Controller inference is below 0.2 ms for logistic regression and about 0.003 ms for the rule controller.
The extra Stream B cost is acceptable in absolute terms, but it is not justified by a unique evidence-collection gain.

## 12. Statistical analysis

Paired question-grouped bootstrap used 2,000 repetitions and seed 42.
All three retrieval conditions of a question stayed together.

Frozen adaptive dual rule minus frozen LR-A:

- complete evidence: +0.0044 [-0.0044, +0.0133]
- supporting-fact recall: +0.0015 [-0.0031, +0.0059]
- preservation: +0.0061 [-0.0062, +0.0190]
- recoverable premature STOP: -0.0044 [-0.0133, +0.0044]
- average steps: +0.0467 [+0.0011, +0.0967]

The frozen dual-stream rule does not show a statistically supported evidence-collection gain over frozen LR-A.

Evidence-first LR-A at threshold 0.83 minus frozen LR-A:

- complete evidence: +0.0878 [+0.0667, +0.1122]
- recoverable premature STOP: -0.0878 [-0.1122, -0.0667]
- average steps: +1.2378 [+1.0855, +1.3956]

A more conservative JEV threshold produces a large, statistically supported evidence gain, paid for with extra retrieval.
Because validation data were reused, these intervals are not sealed-test confirmation.

## 13. Final controller recommendation

Scenario: **C**.

Equivalent JEV-only approaches match dual-stream approaches under evidence-first evaluation.
The previous selection should change if evidence collection is the primary objective, but the change is mainly a more conservative operating point, not a demonstrated Stream B advantage.

Recommended after review, not activated:

- Proposed dual-stream research candidate: existing `LR-AB` at threshold **0.78**
- Strongest JEV-only evidence-first stopper: existing `rule_consecutive_jev_0.85`
- Learned JEV-only reference: existing `LR-A` at threshold **0.82**
- Stream C technique for the retained dual-stream candidate: logistic regression
- Default demonstration policy after approval: JEV-only, not the dual-stream rule

The Step 7.1 frozen controller should remain unchanged until this recommendation is reviewed and approved.
The frozen proposed controller remains `rule_adaptive_dual_0.70_bump_0.10`.
The frozen JEV-only baseline remains LR-A at threshold 0.64.

Differences from the Step 7.1 freeze, if later approved:

- The dual-stream research candidate would move from the adaptive rule to LR-AB at 0.78.
- The JEV-only reference would move from LR-A 0.64 to LR-A 0.82, or to the consecutive JEV rule.
- Both changes collect about 8 percentage points more complete evidence, at the cost of about one extra retrieval step.

These recommendations use development validation data only.

## 14. Testing

The following tests were run and passed:

- `tests/test_step7_2_evidence_first.py`: 7 tests passed
- `tests/test_step7_1_controller.py`: 10 tests passed
- `tests/test_step7_controller.py`: 13 tests passed

Verified behaviours include split isolation, sealed-path refusal, supporting-fact recall, complete-evidence calculation, recoverable-trajectory identification, preservation numerator consistency, first-STOP replay, insufficient-evidence budget exhaustion, condition aggregation, matched operating points, and question-grouped bootstrap.

## 15. Limitations

- Offline replay cannot change later retrieval after a STOP.
- Labels measure annotated supporting-sentence coverage, not answer accuracy.
- Validation was reused for earlier threshold selection and for this retrospective review.
- The retrieval budget is six steps.
- 27.3% of validation trajectories never collect complete evidence, independent of the stopping controller.
- HotpotQA supporting-fact precision understates useful retrieved sentences.
- The sealed fresh test remains unused.

## 16. Readiness for Step 8

Live RAG integration can proceed after this review is acknowledged.
Step 8 should keep the frozen Step 7.1 policies loadable until a revised operating point is approved.
The live loop must compute Stream B features from the current prefix only, keep gold labels out of the controller, distinguish budget exhaustion from controller STOP, and measure answer accuracy rather than supporting-fact coverage alone.

Further open-ended controller optimisation is not required before live integration.
Independent confirmation still belongs to the sealed test.

## Research conclusions

These are retrospective development findings.

1. The previous 20% premature-stop / minimum-steps rule selected cheap operating points that preserved only about 84% of achievable complete evidence.
2. Additional retrieval provides meaningful evidence gains. Moving frozen LR-A from 3.727 to 4.758 steps raises complete evidence from 61.1% to 69.2%.
3. Dual-stream controllers at the Step 7.1 points collect somewhat more evidence than JEV-only logistic regression, but they also retrieve longer, and JEV-plus-step matches much of that gain.
4. At equal evidence preservation, Stream B does not collect meaningfully more required evidence than a conservative JEV-only controller.
5. The original research objective is only partly supported. Premature stopping exists, and recoverable evidence is lost. The dual-stream controller has not demonstrated a unique reliability or evidence-collection advantage.
6. The sealed test is still required before any final research claim.
