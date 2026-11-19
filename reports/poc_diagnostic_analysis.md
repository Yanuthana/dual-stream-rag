# Diagnostic analysis of the dual-stream stopping controller

This report explains the behaviour of the current proof-of-concept. It does not replace Stream A, change the published threshold, or retrain the saved controller. The published metrics in `outputs/metrics/` and the model in `outputs/models/controller_normal_logistic_regression.json` are unchanged.

All numbers below were computed from the saved trajectories, splits, and that saved model. The calculation can be repeated with:

```bash
python scripts/diagnose_poc.py
```

The full numeric dump is `outputs/diagnostics/diagnostic_results.json`.

The test set has 20 HotpotQA questions. A change of one question moves a rate by 0.05. Counts are reported beside rates for that reason. This study does not compare the controller with HALT, and evidence sufficiency here is not the same thing as a correct answer. No answer was generated.

## 1. How to read the published numbers

On the normal test set the saved controller stops at loop 2 for 9 questions, loop 3 for 9 questions, and loop 4 for 2 questions. It never stops at loop 1, and it never uses loop 5 or 6. The mean of 2.65 loops is that narrow window.

That pattern is the main clue. The controller is not waiting until a sufficiency score crosses a meaningful boundary. It is stopping inside a small range of loop counts.

## 2. Methodology audit

### 2.1 Premature stopping

For each test question the policy walks the saved trajectory from loop 1 onward and stops at the first step whose decision is STOP. If it never says STOP, it uses the last saved step.

A stop is **premature** when both of these are true:

1. The chosen step is earlier than the last step in that trajectory.
2. At the chosen step, at least one annotated supporting sentence is still missing.

The rate is `premature questions / all evaluated questions`. On the normal test set that is **9 / 20 = 0.45**. The denominator is all 20 questions, including questions that never become sufficient.

A stop is **successful** when the controller stops before the last step and every annotated supporting sentence is already present. That is **11 / 20 = 0.55**.

These two rates add to 1.00 on every condition in this run, because the dual-stream controller stopped before the last step on all 20 test questions. Nothing was left in the “ran to the budget” bin.

Two consequences follow.

- The fixed-budget baseline has a premature-stop rate of 0 and a successful-stop rate of 0. It always takes the last step, so it cannot meet either definition. Its 0.921 coverage is the right number to compare. Its 0 premature rate does not mean every question had complete evidence. At the final step, 16 of 20 normal test questions are sufficient and 4 are not. Mean final coverage is 0.921.
- A premature stop is not always a stop that threw away a fact the retriever was about to find. Of the 9 normal premature stops, 5 would have become sufficient on a later saved step. The other 4 stay incomplete even at loop 6, and their coverage does not rise after the stop. Section 6 separates those cases.

### 2.2 Supporting-fact coverage

Coverage at a step is

`number of annotated supporting sentences found / number of annotated supporting facts`.

The reported “evidence coverage” is the mean of that fraction at the chosen stopping step. It is not the fraction of questions with full coverage.

Matching is sentence-level. Each HotpotQA supporting fact is a pair `(title, sentence index)`. The checker loads that exact sentence from the question’s context, collapses whitespace, and asks whether the full sentence string occurs inside the accumulated retrieved text. A fact counts as missing when the sentence index is out of range or the string is absent.

On all 600 normal-condition steps (1,398 fact checks) this string check agreed with the retrieved document ids. There was no case where the sentence text appeared without the annotated sentence having been retrieved, and no case where the annotated sentence id was retrieved but the text match failed. Coverage did not fall on a later step. Every normal trajectory has 6 steps.

The label is still a proxy. It requires the annotated sentences, not merely enough text for a person to answer. A short annotated sentence such as “It contains three species:” is missing until that exact sentence is retrieved.

Gold supporting facts are used to build the training label and the evaluation label. They are not features. The question answer is not a feature.

### 2.3 Splits and conditions

`data/splits.json` contains 60 train, 20 validation, and 20 test question ids. The three sets are disjoint and cover all 100 questions. Every retrieval condition contains the same 100 question ids. Training uses only normal-condition trajectories and only the train ids. The published threshold is chosen on the normal validation questions. The same saved controller is then applied to the test questions under all three conditions.

One training detail changes how the label should be understood. On the normal training questions there are 173 CONTINUE steps and 187 STOP steps. The config comment that says there are more CONTINUE steps than STOP steps does not match this run. A step is labelled STOP whenever evidence is already sufficient, including every later step after the first sufficient one. The positive class is therefore inflated by steps that simply continued after the evidence was already complete.

### 2.4 Are the controllers evaluated on the same trajectories?

Yes. Fixed budget, semantic-only, the heuristic, and the dual-stream controller are applied to the same enriched trajectory for each test question. Only the stopping rule changes.

The threshold procedures are not the same, and that matters:

| Controller | What is tuned on validation | What that tuning actually did here |
|---|---|---|
| Dual-stream | Step-level F1 of the STOP class. Each step is classified on its own. | Selected probability 0.35. Validation STOP F1 = 0.793. |
| Semantic-only | Question-level F1 of “stopped early and evidence was sufficient.” | Selected score threshold 0.05. |
| Heuristic | The same question-level F1, over a grid of overlap and semantic cutoffs. | Selected overlap ≥ 0.0 and semantic score ≥ 0.1. |

The semantic-only sweep is tied from 0.05 through 0.75. Every validation Stream A score is between 0.728 and 0.896, so every threshold in that range stops at loop 1 on every validation question. The code keeps the first tied value, which is 0.05. The number 0.05 is a tie-break, not a threshold that was uniquely best. On the test set the same rule stops at loop 1 for all 20 questions: 3 of those first loops are sufficient (successful-stop rate 0.15) and 17 are not (premature-stop rate 0.85).

The heuristic collapses for a different reason, documented in Section 4. With the selected cutoffs it almost never fires, so its test numbers match fixed budget: 6.0 loops, coverage 0.921, premature rate 0.

### 2.5 Does each decision use only information available at that step?

Yes for the controller call itself. At step *k* the feature vector contains the Stream A score of the evidence accumulated through step *k*, the Stream B statistics of the documents retrieved at step *k* compared with earlier steps, and the step index *k*. The walk stops at the first STOP, so later steps do not vote.

Stream B’s document history and entity history are updated after the step is scored, so they contain only earlier loops. The label at step *k* is computed from evidence accumulated through step *k*.

There is a mismatch between the label and Stream A. The label sees the full accumulated string. Stream A does not. That is described in Section 3. It is a blinded feature, not a leak of future evidence.

### 2.6 Stream A cache

The current training script stores one cache per condition:

`outputs/verifier_cache/{condition}/stream_a_cache.json`

Each file has 600 entries. Every enriched step finds its key, and the cached score matches the score stored on the trajectory. The key is `{question_id}|||{step}`. It does not include the evidence text or a hash of it.

Condition directories keep the three conditions apart. Where the normal and distractor evidence strings differ, the scores differ on 541 of 600 paired steps. The 15 pairs with different text and the same score have the same first 256 tokens. The same is true of all 62 ranking-degraded pairs with different text and the same score. Those ties come from the model window in Section 3, not from reading another condition’s cache.

The cache is safe for the files that were just rebuilt. It would be unsafe if a trajectory were regenerated and the old cache were kept, because a changed evidence string at the same question and step would reuse the old score. A content hash would remove that risk. The saved enriched files used for this report do not have that stale-score problem.

`robustness.py` seeds distractor sampling and ranking shuffles with Python’s built-in `hash()` of the question id. That hash changes across processes unless `PYTHONHASHSEED` is fixed. The evaluated trajectory files are stable. Regenerating Condition B or C in a new process can produce a different corpus. New robustness runs should replace `hash()` with a stable digest before anyone relies on a regenerated file.

## 3. Stream A diagnosis

Stream A in this run is `sentence-transformers/all-MiniLM-L6-v2`. The stored score is cosine similarity between the question and the accumulated evidence, mapped from \([-1, 1]\) to \([0, 1]\) by `(cosine + 1) / 2`. It is a similarity score. It is not a probability that the evidence is sufficient.

### 3.1 The score cannot see later hops

The model reads at most 256 tokens. The verifier also cuts the string at 2,048 characters, but the token window is the limit that binds. Accumulated evidence is append-only, so once the first 256 tokens are full, text added by later loops is ignored. Recomputing the cosine from the saved text reproduces the cached scores exactly, including the frozen values.

On the normal test set:

| Loop | Questions whose evidence already exceeds 256 tokens | What happens to the score on the next loop |
|---|---|---|
| 1 | 1 / 20 | Frozen for that 1 question |
| 2 | 14 / 20 | Frozen from loop 2 to loop 3 for those 14 |
| 3 | 20 / 20 | Frozen from loop 3 to loop 4 for all 20 |
| 4 and 5 | 20 / 20 | Frozen from loop 4 to loop 5 for all 20 |

By the time a multi-hop question usually receives its second supporting fact, Stream A is often still looking at the first retrieval. On 158 of 600 normal steps the string is also longer than the 2,048-character cap.

This is why the mean score barely moves across loops. On the test set the mean score is 0.813 at loop 1 and 0.811 at loop 6.

### 3.2 Does the score separate sufficient from insufficient steps?

No. Higher similarity does not mean the supporting sentences are present.

Normal condition, one row per saved step:

| Split | Steps | Sufficient steps | Mean score when sufficient | Median when sufficient | Mean when insufficient | Median when insufficient | Mean gap | ROC-AUC | Precision-recall AUC | Prevalence of sufficient steps |
|---|---|---|---|---|---|---|---|---|---|---|
| Train | 360 | 187 | 0.807 | 0.811 | 0.800 | 0.806 | +0.007 | 0.530 | 0.543 | 0.519 |
| Validation | 120 | 75 | 0.815 | 0.827 | 0.822 | 0.823 | −0.007 | 0.435 | 0.601 | 0.625 |
| Test | 120 | 66 | 0.817 | 0.828 | 0.809 | 0.842 | +0.008 | 0.515 | 0.563 | 0.550 |
| Test, distractor condition | 120 | 51 | 0.809 | 0.817 | 0.812 | 0.851 | −0.003 | 0.420 | 0.433 | 0.425 |

ROC-AUC near 0.5 means the score ranks a sufficient step no better than chance. On validation and on the distractor test set the AUC is below 0.5: the insufficient steps have the higher scores. Precision-recall AUC should be read against the prevalence in the last column. On the normal test set, 0.563 is only slightly above the 0.550 base rate.

The test-set ranges overlap almost completely. Sufficient steps run from 0.583 to 0.945. Insufficient steps run from 0.561 to 0.927.

Empirical sufficiency rate by score bin, normal test set:

| Score bin | Steps | Fraction that are actually sufficient | Mean score in the bin |
|---|---|---|---|
| 0.50–0.60 | 6 | 0.50 | 0.579 |
| 0.60–0.70 | 1 | 0.00 | 0.658 |
| 0.70–0.80 | 28 | 0.46 | 0.748 |
| 0.80–0.90 | 77 | 0.61 | 0.846 |
| 0.90–1.00 | 8 | 0.38 | 0.918 |

The highest bin is less often sufficient than the 0.80–0.90 bin. The early, short, on-topic retrieval often receives the highest similarity, before the second-hop sentence has been found.

### 3.3 Confusion matrix at the selected semantic threshold

The validation sweep’s selected Stream A threshold is 0.05. Every test score is above 0.55, so the rule predicts STOP at every step:

|  | Predicted CONTINUE | Predicted STOP |
|---|---|---|
| Truly insufficient | 0 | 54 |
| Truly sufficient | 0 | 66 |

That matrix is the operating point used by the semantic-only baseline. It is not evidence that the score separates the classes. A threshold of 0.5 does the same thing, because no score in this experiment falls below 0.5.

### 3.4 What calibration numbers would say if the score were treated as a probability

The following numbers are the error of that reading. They are not estimates of a calibrated probability.

On the normal test steps, the Brier score is 0.319 and the 10-bin expected calibration error is 0.263. In the busiest bin the mean score is 0.846 while the fraction of sufficient steps is 0.610. The score sits well above the event it would be asked to predict.

The logistic-regression output is a different object. It is trained as a probability of the STOP label. On normal validation steps its ROC-AUC is 0.728, its precision-recall AUC is 0.822, its Brier score is 0.215, and its 10-bin calibration error is 0.135. On normal test steps the same figures are ROC-AUC 0.710, precision-recall AUC 0.721, Brier score 0.218, and calibration error 0.086. Several probability bins contain only 3 to 20 steps, so the bin-wise gaps are noisy. The useful contrast is that the classifier probability has rank signal and the raw cosine score does not.

At the published threshold 0.35, step-level classification on the normal test set is:

|  | Predicted CONTINUE | Predicted STOP |
|---|---|---|
| Truly insufficient | 23 | 31 |
| Truly sufficient | 10 | 56 |

This matrix classifies every step independently. The question-level premature rate of 9/20 is the sequential policy, which stops at the first positive step and then leaves the trajectory. Both numbers describe the same model. They answer different questions.

### 3.5 Which features the saved model actually uses

Coefficients of the saved logistic regression, multiplied by the training-set standard deviation so that features on different scales can be compared:

| Feature | Coefficient | Training standard deviation | Coefficient × standard deviation |
|---|---|---|---|
| step | 0.430 | 1.708 | 0.735 |
| new_entity_ratio | −1.504 | 0.185 | −0.278 |
| new_entity_count | 0.035 | 4.620 | 0.161 |
| score_margin | 0.815 | 0.186 | 0.152 |
| stream_a_score | 0.877 | 0.058 | 0.050 |
| saturation_flag | −0.115 | 0.105 | −0.012 |
| new_doc_count | 0.005 | 0 | no effect |
| doc_overlap_ratio | 0.000 | 0 | no effect |

The intercept is −1.054.

The step index dominates. Moving one loop later adds 0.43 to the log-odds. Stream A’s entire training spread, one standard deviation, adds about 0.05. A large swing in cosine, from 0.55 to 0.94, changes the log-odds by about 0.34, which is still less than one extra loop.

`doc_overlap_ratio` is 0 on all 600 steps of every condition. `new_doc_count` is 3 on all 600 steps. The retriever refuses to return a sentence it has already returned (`exclude_ids` is the set of seen ids). Overlap was designed to detect repeated documents. This retriever never repeats one, and it always returns 3 new sentences while the corpus lasts. Both features are constants. A constant cannot tell the classifier whether to stop. The saturation flag is 1 on only 4 of 600 normal steps, and on 0 of 600 distractor steps.

The negative weight on `new_entity_ratio` does push toward CONTINUE while many new names are still appearing. On the premature stops that ratio is still high, around 0.73 to 0.89. The step weight overcomes it once the loop index reaches 1 or 2 and the probability crosses 0.35.

## 4. Feature ablation

Each row is a new logistic regression trained on the normal training questions only. The threshold maximises step-level STOP F1 on the normal validation questions, using the same grid and the same class weighting as the published model. The published model file was not overwritten. The full-feature rerun matches the saved controller on every reported test figure.

Test questions, 20 per condition. Premature rate, successful-stop rate, mean loops, and mean coverage use the definitions in Section 2.

| Feature set | Validation threshold | Validation STOP F1 | Condition | Premature | Successful | Mean loops | Mean coverage |
|---|---|---|---|---|---|---|---|
| A. Stream A only | 0.05 | 0.769 | normal | 0.85 | 0.15 | 1.00 | 0.517 |
| A. Stream A only | 0.05 | 0.769 | distractor | 0.90 | 0.10 | 1.00 | 0.467 |
| A. Stream A only | 0.05 | 0.769 | ranking degraded | 0.85 | 0.15 | 1.00 | 0.517 |
| B. Stream A + new-entity count and ratio | 0.40 | 0.793 | normal | 0.70 | 0.30 | 1.65 | 0.633 |
| B. Stream A + new-entity count and ratio | 0.40 | 0.793 | distractor | 0.75 | 0.25 | 1.60 | 0.558 |
| B. Stream A + new-entity count and ratio | 0.40 | 0.793 | ranking degraded | 0.70 | 0.30 | 1.65 | 0.658 |
| C. Stream A + overlap and new-document count | 0.05 | 0.769 | normal | 0.85 | 0.15 | 1.00 | 0.517 |
| C. Stream A + overlap and new-document count | 0.05 | 0.769 | distractor | 0.90 | 0.10 | 1.00 | 0.467 |
| C. Stream A + overlap and new-document count | 0.05 | 0.769 | ranking degraded | 0.85 | 0.15 | 1.00 | 0.517 |
| D. Stream A + BM25 score margin | 0.05 | 0.769 | normal | 0.85 | 0.15 | 1.00 | 0.517 |
| D. Stream A + BM25 score margin | 0.05 | 0.769 | distractor | 0.90 | 0.10 | 1.00 | 0.467 |
| D. Stream A + BM25 score margin | 0.05 | 0.769 | ranking degraded | 0.85 | 0.15 | 1.00 | 0.517 |
| E. Stream A + all current features, including step | 0.35 | 0.793 | normal | 0.45 | 0.55 | 2.65 | 0.804 |
| E. Stream A + all current features, including step | 0.35 | 0.793 | distractor | 0.65 | 0.35 | 2.60 | 0.679 |
| E. Stream A + all current features, including step | 0.35 | 0.793 | ranking degraded | 0.40 | 0.60 | 2.50 | 0.829 |

Reading the table:

- A, C, and D behave like the semantic-only baseline. They stop at loop 1. Overlap has no variance, so adding it cannot change the decision. Score margin does not create a validation F1 gain over Stream A alone under this selection rule, and the resulting policy still stops immediately.
- B, the new-entity features, is the only partial set that waits at all. It reduces normal premature stopping from 0.85 to 0.70 and raises coverage from 0.517 to 0.633. It still stops every test question by loop 3 or earlier, and it remains well short of the full model.
- E matches the published controller. Its validation STOP F1 (0.793) is the same as B’s (0.793) to three decimals, but its question-level premature rate is much lower (0.45 versus 0.70). Step-level F1 hid that difference. The feature that creates the published operating point is the loop index, together with the entity-gain signal, not Stream A and not document overlap.

The heuristic baseline is the non-learned version of the same dead features. Its validation search returned “overlap at least 0 and semantic score at least 0.1.” Overlap is always 0, so any higher overlap cutoff never fires. Every semantic score is above 0.5, so every semantic cutoff in the search grid is always passed. The rule reduces to “stop when the saturation flag is 1.” That flag is on for 4 of 600 normal steps. On the test questions it does not fire before the end, so the heuristic copies fixed budget.

## 5. Threshold sensitivity on validation only

The curve below uses the saved classifier and the 20 normal validation questions. No test question was used to prefer a threshold. The published choice, marked in the table, is the threshold with the highest step-level STOP F1.

Fixed budget on these same 20 validation questions uses 6 loops and reaches mean coverage 0.942. That is the right-hand end of the curve.

| Threshold | Step-level STOP F1 | Premature rate | Successful-stop rate | Mean loops | Mean coverage | Questions that run to loop 6 |
|---|---|---|---|---|---|---|
| 0.05–0.15 | 0.769 | 0.70 | 0.30 | 1.00 | 0.642 | 0 |
| 0.20 | 0.775 | 0.70 | 0.30 | 1.20 | 0.642 | 0 |
| 0.25 | 0.775 | 0.60 | 0.40 | 1.85 | 0.717 | 0 |
| 0.30 | 0.779 | 0.50 | 0.50 | 2.15 | 0.767 | 0 |
| **0.35 (published)** | **0.793** | **0.40** | **0.60** | **2.45** | **0.825** | **0** |
| 0.40 | 0.756 | 0.40 | 0.60 | 2.85 | 0.825 | 0 |
| 0.45 | 0.704 | 0.35 | 0.65 | 3.60 | 0.842 | 0 |
| 0.50 | 0.662 | 0.35 | 0.65 | 3.90 | 0.842 | 0 |
| 0.55 | 0.661 | 0.25 | 0.70 | 4.30 | 0.867 | 1 |
| 0.60 | 0.617 | 0.20 | 0.70 | 4.65 | 0.867 | 2 |
| 0.65 | 0.505 | 0.10 | 0.50 | 5.35 | 0.917 | 8 |
| 0.70 | 0.408 | 0.10 | 0.25 | 5.65 | 0.917 | 13 |
| 0.75 | 0.235 | 0.00 | 0.05 | 5.95 | 0.942 | 19 |
| 0.80–0.95 | ≤ 0.077 | 0.00 | 0.00 | 6.00 | 0.942 | 20 |

A more conservative threshold does reduce premature stopping while keeping some of the loop saving.

- At 0.55, validation premature stopping falls from 8/20 to 5/20. Mean loops rise from 2.45 to 4.30, still below the budget of 6. Coverage rises from 0.825 to 0.867. Successful early stops rise from 12/20 to 14/20.
- At 0.65, premature stopping is 2/20 and coverage is 0.917, close to the full-budget coverage of 0.942. Mean loops are 5.35, so most of the efficiency gain is gone. Successful early stops fall to 10/20 because many questions now run to the last step and those stops are not counted as “early.”

The F1 rule prefers 0.35 because that rule scores every step on its own and rewards catching the many late STOP labels. It does not score the question-level trade-off in the table. This report does not adopt a new threshold. Doing so from the test set would leak the test questions into the choice. A later experiment can freeze a validation rule that explicitly balances premature rate, coverage, and loops, and only then touch the test set once.

## 6. Failure cases

There are 9 premature stops on the normal test set. Five would become sufficient if the controller had continued. Four never become sufficient inside the six saved loops, and coverage stays flat after the stop. In those four, the stopping rule is not what leaves the fact missing. The retriever does not return it.

Stop probabilities on these nine cases sit between 0.40 and 0.50, just above the published threshold of 0.35. Document overlap is 0 and the saturation flag is 0 in every case. Stream B is not telling the model that retrieval has run out of new documents.

### 6.1 Recoverable: the second-hop sentence was still ahead

**Super Bowl at the Miami Dolphins’ stadium.** Stopped at loop 2. Coverage 0.67. Stream A 0.878. Stop probability 0.411.

Evidence in hand included the opening sentence of the Super Bowl XXIX article and the sentence saying Hard Rock Stadium is the home of the Miami Dolphins. The missing sentence was Super Bowl XXIX, sentence 1: “The 49ers defeated the Chargers by the score of 49–26, becoming the first team to win five Super Bowls.” The first loop had retrieved a playoff sentence that mentions the same game, plus the stadium sentence. The controller stopped one loop after that, while new-entity ratio was still 0.78. The missing sentence appears at loop 6. Stream A is already frozen at 0.873 from loop 3 onward, so it cannot register that the sentence arrived.

**Greyia and Calibanus.** Stopped at loop 2. Coverage 0.67. Stream A 0.927, the highest similarity among the nine failures. Stop probability 0.404.

Loop 1 retrieved “Greyia is a genus of plant in family Melianthaceae” and “Calibanus is a genus of two species…” The missing fact is the next Greyia sentence: “It contains three species:”. The comparison question needs that count. The score is high because both genus names are already in a short, on-topic context. The missing sentence arrives at loop 4. New-entity ratio at the stop was 0.75, so the trajectory features had not saturated.

**Edward Dmytryk or Otto Preminger.** Stopped at loop 3. Coverage 0.50. Stream A 0.581, the lowest similarity among the nine. Stop probability 0.471.

This case shows the step weight overriding Stream A. The score is near the bottom of the observed range, but the loop index is 2, and the probability is still above 0.35. The retrieved sentences are film titles involving the two directors. The Preminger biography sentence is present. The missing sentence is the Dmytryk biography: “Edward Dmytryk (September 4, 1908 – July 1, 1999) was a Canadian-born American film director.” It arrives on the next loop. Overlap is 0 and saturation is 0. The model did not stop because retrieval looked finished. It stopped because loop 3 is inside the window where the step feature pushes the probability over the threshold.

**The 2008 beer acquisition.** Stopped at loop 2. Coverage 0.50. Stream A 0.847. Stop probability 0.409.

The evidence mentions InBev in the Shangy’s lawsuit sentence and does not contain the InBev sentence that names the 2008 Anheuser-Busch acquisition. That sentence arrives at loop 6. From loop 4 onward Stream A is frozen, so the arrival is invisible to the semantic score.

**The Alex Cox film from a 1606 play.** Stopped at loop 3. Coverage 0.33. Stream A 0.772. Stop probability 0.460.

Loop 1 found “It was directed by Alex Cox and adapted for the screen by Frank Cottrell Boyce,” which is a sentence about *Revengers Tragedy*, but not the annotated title sentence and not the sentence that casts Diana Quick as the Duchess. Later loops drift to other Alex Cox films, other 1606 plays, and other Diana Quick credits. Both missing *Revengers Tragedy* sentences are present by loop 5. The stop at loop 3, with 14 new entities and a new-entity ratio of 0.82, cuts the trajectory off before that.

### 6.2 Not recoverable inside the budget

**Moon trees and the Command Module nickname.** Stopped at loop 2. Coverage 0.50. Stream A 0.820. Stop probability 0.402.

Loop 1 retrieved the Moon-tree sentence naming Stuart Roosa and Apollo 14. Loop 2 retrieved Roosa’s biography, which says he “was the Command Module Pilot for the Apollo 14 mission,” and a second sentence that says the mission landed Alan Shepard and Edgar Mitchell. The annotated missing sentence is Roosa, sentence 2, which names the Command Module “Kitty Hawk.” Coverage stays 0.50 through loop 6. Continuing would not have satisfied the label inside this trajectory. The early stop and the retrieval miss are separate facts. The label also does not give credit for a partial biography that never states the nickname.

**Case McCoy and Colt McCoy.** Stopped at loop 2. Coverage 0.75. Stream A 0.859. Stop probability 0.498.

Three of the four annotated sentences are present, including both brothers’ introductions and the sentence that they are brothers. The missing sentence is Colt McCoy, sentence 1, which says he played college football at the University of Texas before being drafted by the Cleveland Browns. Case McCoy’s sentence already says he played for the Texas Longhorns. The annotated Colt sentence is never retrieved, and coverage stays 0.75 from the stopping step through loop 6. New-entity count at the stop is 24, so the model stopped while the step was still introducing many names.

**Chaerophyllum or Cryptanthus.** Stopped at loop 3. Coverage 0.50. Stream A 0.857. Stop probability 0.426.

The retriever finds Chaerophyllum sentences and several unrelated sentences that literally say “various places,” including a barn description and a sentence about Quakers in Europe. The missing fact is Cryptanthus, sentence 3: “All species of this genus are endemic to Brazil.” It is still missing at loop 6. The high similarity is topical overlap with the question wording, which is the behaviour Section 3 measured. Follow-up queries that append those surface phrases pull in more of the same wording.

**The 2007 Telugu film.** Stopped at loop 3. Coverage 0.67. Stream A 0.719. Stop probability 0.401.

The trajectory links Wertmüller’s 1974 film to the 2002 remake and then to *Chirutha* as an unofficial copy, and it finds the *Chirutha* opening sentence. The missing sentence is the cast sentence naming Neha Sharma. Coverage remains 0.67 through loop 6.

### 6.3 Where the dual-stream controller does better than semantic-only

On 8 of the 20 normal test questions, semantic-only stops at loop 1 with incomplete evidence, and the dual-stream controller does not. In all 8, the later stop is sufficient.

Semantic-only stops at loop 1 because every first-loop score is above 0.05. The dual-stream model almost never stops at loop 1: the step feature has not yet added its 0.43 to the log-odds, and the first loop’s new-entity ratio pushes the other way. It then stops at loop 2, 3, or 4. When the missing sentence happens to arrive inside that window, the extra wait is enough.

Examples, all on the normal test set:

| Question | Semantic-only stop | Coverage then | Dual-stream stop | Coverage then | What the extra loops added |
|---|---|---|---|---|---|
| City of the company Fastjet Tanzania was founded as part of | Loop 1 | 0.50 | Loop 3 | 1.00 | The second supporting sentence arrived at loop 2. The controller stopped one loop later. |
| New York State Route 9R’s parent route | Loop 1 | 0.67 | Loop 2 | 1.00 | One additional loop completed the supporting sentences. |
| Country themed by the Huis Ten Bosch train park | Loop 1 | 0.33 | Loop 2 | 1.00 | Loop 1 had one of three facts. Loop 2 had all three. |
| Olivia DeJonge film directed by Shyamalan | Loop 1 | 0.50 | Loop 2 | 1.00 | The second hop arrived on the next retrieval. |
| Band that has been around longer, Mazzy Star or Pendragon | Loop 1 | 0.50 | Loop 3 | 1.00 | Evidence became sufficient at loop 3, which is where the controller stopped. |

The improvement over semantic-only is real on this sample: 17 premature stops versus 9, mean coverage 0.517 versus 0.804, at a cost of 1.65 extra loops on average. The mechanism is “do not stop on the first hop,” which the step feature implements. It is not a detector that the supporting sentences are present. On the 5 recoverable failures, the required sentence arrives after that narrow window. On the 4 unrecoverable failures, it never arrives.

## 7. Behaviour when retrieval changes

The same normal-trained controller is applied without retraining.

| Condition | Premature | Of which a later loop would have completed the facts | Of which the facts are never all retrieved in 6 loops | Successful early stops | Mean loops | Mean coverage at stop | Questions sufficient if the full budget is used |
|---|---|---|---|---|---|---|---|
| Normal | 9 / 20 | 5 | 4 | 11 / 20 | 2.65 | 0.804 | 16 / 20 |
| Distractor passages added | 13 / 20 | 6 | 7 | 7 / 20 | 2.60 | 0.679 | 13 / 20 |
| Ranking shuffled on some steps | 8 / 20 | 5 | 3 | 12 / 20 | 2.50 | 0.829 | 17 / 20 |

The distractor premature rate rises from 0.45 to 0.65. Most of that rise is questions whose supporting sentences are never all retrieved inside the budget: 4 questions in the normal condition, 7 with distractors. The number of stops that quit before a later successful loop stays nearly flat, 5 then 6. Mean loops also stay near 2.6. The controller does not become much more impatient. The corpus becomes less likely to contain the required sentences in the first six loops, and because the controller always stops early, every one of those retrieval misses is labelled premature.

Full-budget coverage falls from 0.921 to 0.854 under distractors. Part of the dual-stream coverage drop, from 0.804 to 0.679, is that retrieval ceiling. The rest is the same early-stop window.

Ranking degradation does not show the same damage on these 20 questions. Premature stops are 8/20, coverage at stop is 0.829, and full-budget sufficiency is 17/20. With a test set this small, that is a single-question movement from the normal result, not a demonstration that the controller is robust. Stream A remains near chance under both altered conditions (distractor test ROC-AUC 0.420). The step feature, which does not look at the documents, keeps the stopping window in loops 2 to 4: distractor stops are 9 at loop 2, 10 at loop 3, and 1 at loop 4.

## 8. Does the evidence support continuing with this design?

Continue with the two-stream comparison, and do not add features or a new model class yet.

What the evidence supports:

- A semantic score used alone, in the form implemented here, stops at the first loop. On the normal test set that is premature for 17 of 20 questions and leaves mean coverage at 0.517.
- Adding trajectory information and training a linear classifier changes that operating point. The published controller cuts premature stops to 9 of 20 and raises mean coverage to 0.804, using 2.65 loops instead of 6. Against the semantic-only baseline, on this sample, the extra wait helps.
- The validation curve shows a real reliability–efficiency trade-off. A higher threshold reduces premature stops and gives up some of the loop saving. The current selection rule does not look at that trade-off.

What the evidence does not support:

- It does not support describing the current Stream A score as an evidence-sufficiency estimate. Its test ROC-AUC is 0.515. After 256 tokens it cannot see new sentences. The highest scores are often the early, incomplete retrievals.
- It does not support document overlap or new-document count as used here. Both are constants, because the retriever never repeats a sentence.
- It does not support the claim that the learned model has discovered when the evidence is complete. The largest weight is the loop index. On the test set the model stops in a band of loops 2 to 4 regardless of condition. Five normal test questions become sufficient only after that band. Four never do, and stopping earlier is not what denies them the fact.
- It does not support a comparison with HALT. HALT was not run.
- It does not support treating fewer loops as a better stop. Fixed budget still reaches coverage 0.921, against 0.804 for the controller, because it is present for the late sentences.

Solution 1 remains a reasonable research direction because the failure of a raw similarity threshold is clear, and a small trajectory signal already changes the stopping window. The next experiment should repair the measurement before it complicates the classifier. Otherwise a new model will be trained to predict a label from a score that cannot see the label’s evidence, plus a feature that is always zero.

## 9. Recommended next experiment

Keep the current controller, metrics, and trajectories as the baseline. Do not retune them on the test set.

1. **Make Stream A sensitive to every retrieved sentence.** On the same saved trajectories, compute a score that cannot freeze after the first 256 tokens. A direct way is to score each retrieved sentence, or each loop’s new sentences, and combine those scores with an explicit rule such as the maximum or a running top-k mean. Record the combination rule before looking at test metrics. This check should happen before replacing the model with an NLI network. An NLI model that receives the same concatenated prefix will go blind for the same reason once its context window fills.
2. **Choose the threshold on validation for the question-level trade-off.** For each candidate threshold, record premature rate, successful-stop rate, mean loops, and mean coverage on the 20 validation questions only. Declare the selection rule in advance, for example the threshold with premature rate at most 0.25 and the lowest mean loops, or a stated weighted cost. Freeze it. Evaluate that one frozen choice on the test set once. Keep the old F1-selected threshold 0.35 in the table so the effect of the selection rule is visible.
3. **Drop or redefine overlap.** Either remove `doc_overlap_ratio` and `new_doc_count` from the feature list, or change the retriever so that a repeat is possible and then measure whether overlap varies. Leaving a constant feature in the model does not test the overlap hypothesis.
4. **Report recoverable and unrecoverable premature stops separately.** The headline premature rate mixes “stopped before a fact that arrived later” with “the six loops never retrieved the fact.” Both belong in the paper. They answer different questions about the controller.
5. **Replace `hash(question_id)` in the robustness sampler** with a stable digest before any trajectory is regenerated. Until that change, treat the current JSONL files as the experiment, not a fresh run of the sampler.

After those five changes, retrain on the normal training questions only and publish the new test table next to the baseline in this report. If a sentence-aware semantic score still has ROC-AUC near 0.5, that is the result to report, and it is the point at which an NLI model becomes the justified next substitution. If the score then separates sufficient from insufficient steps, the same ablation in Section 4 will show whether trajectory features still add anything beyond the loop index.
