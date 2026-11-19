# PoC Research Findings: Dual-Stream Evidence-Aware Retrieval Stopping Controller

*Generated: 2026-10-18 22:56*

---

## 1. Research Objective

This experiment tests whether a **dual-stream stopping controller** — combining
(A) a lightweight semantic evidence-sufficiency estimator with (B) retrieval
trajectory dynamics — reduces premature retrieval stopping in multi-hop
Retrieval-Augmented Generation (RAG) under changing retrieval conditions.

This is a **Proof of Concept (PoC)**, not a production system.  The goal is
to assess feasibility and identify problems before committing to a full research
programme.

**Research question (scoped to this PoC):**
To what extent can combining semantic evidence sufficiency with retrieval-progress
features reduce premature stopping compared to a semantic-only baseline, under
controlled HotpotQA retrieval conditions?

---

## 2. Experimental Setup

| Parameter | Value |
|---|---|
| Dataset | HotpotQA development set (distractor split) |
| Questions | 100 (seed 42 sample; pre-selected in `hotpot_n100_seed42.gold.json`) |
| Mode | full |
| Retrieval | BM25 over per-question context passages (closed corpus) |
| Top-K | 3 |
| Max loops | 6 |
| Stream A model | sentence-transformers/all-MiniLM-L6-v2 |
| Stream B | spaCy en_core_web_sm NER + 3 trajectory statistics |
| Classifier | logistic_regression (class_weight=balanced) |
| Train/Val/Test split | 60% / 20% / 20% (question-level, seed 42) |
| Hardware | CPU-only (M1 Mac or Google Colab) |
| Offline replay | Yes — trajectories pre-generated, all policies evaluated on same data |

**Ground-truth label:** `evidence_sufficient = True` iff ALL annotated
HotpotQA supporting sentences appear verbatim in accumulated evidence.
This is a proxy label, not a guarantee of answer correctness (see Limitations).

---

## 3. Implemented Approach

### Stream A — Semantic Evidence Sufficiency Estimator
Uses `sentence-transformers/all-MiniLM-L6-v2` (cross-encoder NLI model, CPU-compatible).
Input: (accumulated_evidence, question).
Output: entailment probability (0–1) after softmax.

**Limitations:**
- Treats the question as an NLI hypothesis, which is an approximation.
- Cannot reason over multi-hop fact chains end-to-end.
- Score is uncalibrated: not a true evidence-sufficiency probability.

### Stream B — Retrieval Trajectory Dynamics
Extracts four features from the retrieval history at each step:
1. **New entity count** (spaCy NER): new named entities introduced at this step.
2. **Document overlap ratio**: fraction of docs already seen in previous steps.
3. **BM25 score margin**: top-1 score minus median of top-K (within-query normalised).
4. **Saturation flag**: rolling average of new entity count ≤ threshold.

**Limitations:**
- Saturation ≠ evidence sufficiency (a poor retriever can saturate on irrelevant content).
- BM25 score margin is not comparable across queries.
- Entity extraction uses a small NER model and will miss some entities.

### Decision Classifier
Logistic Regression on the 8-feature vector `[stream_a_score, new_entity_count,
new_entity_ratio, doc_overlap_ratio, new_doc_count, score_margin, saturation_flag, step]`.
Decision threshold selected on the **validation set** by maximising STOP-class F1.

---

## 4. Baselines

| Baseline | Description |
|---|---|
| Fixed Budget | Always retrieve for all 6 loops. Upper bound of coverage. |
| Semantic-Only | Stop when Stream A score ≥ threshold (val-selected). |
| Heuristic | Stop when saturation + overlap + semantic safety check (val-selected thresholds). |
| Dual-Stream | Logistic Regression on combined Stream A + Stream B features. |

**Note:** None of these baselines reproduce HALT. HALT uses a 3B-parameter
LoRA verifier and requires a CUDA GPU. Comparing against HALT would require
running both systems under compatible conditions (same trajectories, same labels).
That comparison is planned for a later stage of the research.

---

## 5. Results (Normal Retrieval Condition)

| Controller | Premature Stop Rate | Avg Loops | Avg Coverage | Successful Stop Rate | STOP F1 |
|---|---|---|---|---|---|
| fixed_budget | 0.000 | 6.00 | 0.921 | 0.000 | 0.372 |
| semantic_only | 0.850 | 1.00 | 0.517 | 0.150 | 0.710 |
| heuristic | 0.000 | 6.00 | 0.921 | 0.000 | 0.372 |
| dual_stream | 0.450 | 2.65 | 0.804 | 0.550 | 0.732 |

*Denominator for all rates: number of questions evaluated.*
*Answer accuracy: NOT measured — no answer generation stage was implemented.*

---

## 6. Robustness Analysis (Changing Retrieval Conditions)

Delta in premature stopping rate relative to Normal (Condition A):

| Controller | normal | distractor | ranking_degraded |
|---|---|---|---|
| fixed_budget | 0.000 | 0.000 (Δ +0.000) | 0.000 (Δ +0.000) |
| semantic_only | 0.850 | 0.900 (Δ +0.050) | 0.850 (Δ +0.000) |
| heuristic | 0.000 | 0.000 (Δ +0.000) | 0.000 (Δ +0.000) |
| dual_stream | 0.450 | 0.650 (Δ +0.200) | 0.400 (Δ -0.050) |

---

## 7. Failure Analysis

**Premature stops (dual-stream, normal condition):** 9 / 20 questions (45.0%)
**Over-retrieval (stopped after earliest sufficient step):** 6 / 20 questions

**Premature stop examples:**
- Question `5a77e96c5542995d8318132d`: stopped at step 1 (coverage at stop: 0.67, earliest sufficient: 5)
- Question `5ab985eb554299131ca42360`: stopped at step 1 (coverage at stop: 0.67, earliest sufficient: 3)
- Question `5ae46b615542995dadf24327`: stopped at step 2 (coverage at stop: 0.50, earliest sufficient: 3)

**Identified failure modes:**
1. **Premature stop due to inaccurate Stream A:** The NLI model assigned a high entailment score before all supporting sentences were retrieved, causing an incorrect STOP decision.
2. **Saturation without sufficiency:** Stream B correctly detected search saturation, but the retrieved evidence was irrelevant.  The heuristic's semantic safety check was meant to prevent this, but Stream A was not reliable enough.
3. **Late stopping (over-retrieval):** The classifier continued retrieving after evidence was already sufficient, wasting retrieval budget.
4. **Evidence never sufficient:** Some questions had no earliest sufficient step within the 6-loop budget.  All controllers ran to the maximum for these questions.

---

## 8. Limitations

1. **Closed-corpus retrieval:** BM25 runs over each question's ~10 HotpotQA
   context passages. Results do not generalise to open-corpus Wikipedia retrieval.

2. **Offline replay:** Trajectories are fixed. Stopping early cannot alter
   subsequent retrieval steps. This underestimates the real benefit of early
   stopping in a live system.

3. **Small training set:** 60 training questions × up to 6 steps =
   at most 360 training examples. Logistic regression is appropriate;
   results on 20 test questions have high variance.

4. **Proxy ground truth:** Coverage of HotpotQA annotated supporting facts is a
   proxy for evidence sufficiency, not a guarantee of answer correctness.

5. **Stream A calibration:** NLI entailment scores are uncalibrated. We cannot
   directly interpret a score of 0.7 as "70% probability that evidence is sufficient."

6. **Follow-up query heuristic:** Entity-augmented queries are a simplified
   approximation of real query reformulation. Results may differ under full
   interactive retrieval.

7. **No answer accuracy measurement:** We measure evidence coverage, not whether
   the correct answer can be extracted from the evidence at stopping time.

---

## 9. Feasibility Conclusion

**Promising**: The dual-stream controller achieved a lower premature stopping rate (0.450) than the semantic-only baseline (0.850), suggesting that trajectory dynamics add useful signal.

These results are based on a small PoC dataset (≤100 questions, ≤20 test questions) with a lightweight NLI model.  Statistical variance is high.  This conclusion should be treated as an initial signal, not a definitive finding.

The next step is to reproduce HALT on the same question set and compare under compatible conditions before drawing broader conclusions about the proposed architecture.

---

## 10. Next Steps

1. Run the full HALT pipeline on the same 100 questions (requires CUDA GPU).
2. Compare HALT's stopping decisions against this controller's decisions using
   the same trajectory data.
3. Investigate whether replacing Stream A with HALT's verifier output improves
   the dual-stream controller (the modular architecture supports this).
4. Expand to 500–1000 questions for more statistically reliable results.
5. Evaluate on open-corpus retrieval (requires Wikipedia index).

---

*This report was generated automatically from experiment results.*
*All figures come from actual runs, not from pre-specified expected values.*
