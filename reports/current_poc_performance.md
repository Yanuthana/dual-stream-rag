# Current PoC Performance Report

This report summarises the **current proof-of-concept (PoC)** implementation and the **saved experimental results already present in this repository**. It does **not** retrain any model, rerun retrieval, or alter any published outputs.

## Scope And Provenance

There is an important distinction between the **current code/configuration** and the **currently saved official results**:

| Item | What the repository currently shows |
|---|---|
| Current implementation/config | `config.yaml` is set to `mode: full`, points to `data/hotpot_n200_seed42.gold.json`, and documents a planned `100 train / 40 val / 60 test` split. |
| Saved PoC evaluation results used in this report | `outputs/metrics/*.json`, `outputs/models/*`, `reports/poc_findings.md`, and `reports/poc_diagnostic_analysis.md` correspond to an **earlier official run on 100 questions** with a **60 train / 20 val / 20 test** split. |
| Saved Stream A comparison results | `experiments/stream_a_comparison/*` is a **separate experiment** that compares Stream A models on the same 100-question setup. It is not the deployed controller evaluation. |

Simple English: the codebase has already been extended toward a larger 200-question setup, but the **measured controller results currently saved in the repo are still from the 100-question PoC run**. All numerical conclusions below are based on those saved results only.

## 1. Current Controller Architecture And Models Used

### Current PoC controller

| Component | Current implementation |
|---|---|
| Retrieval backbone | BM25 over a **closed per-question corpus** |
| Retrieval per loop | Top-`k = 3` passages |
| Maximum retrieval loops | `6` |
| Follow-up query strategy | `entity_augmented` |
| Stream A in current saved PoC | `sentence-transformers/all-MiniLM-L6-v2` used as a **cosine-similarity fallback** |
| Stream B | Trajectory features: `new_entity_count`, `new_entity_ratio`, `doc_overlap_ratio`, `new_doc_count`, `score_margin`, `saturation_flag`, `step` |
| Final stopping controller | `logistic_regression` |
| Class weighting | `balanced` |
| Validation-selected threshold | `0.35` |

### What each part does

- **Stream A** estimates whether the retrieved evidence looks sufficient.
- **Stream B** tracks whether retrieval still appears to be making progress.
- The **logistic regression controller** combines both signals and predicts `STOP` or `CONTINUE`.

Simple English: the system does not stop based on one semantic score alone. It combines a semantic signal with retrieval-progress signals, then lets a trained classifier decide when to stop.

## 2. Dataset Size And Train/Test Splits

### Current saved controller results

| Aspect | Saved official PoC evaluation |
|---|---|
| Dataset source | HotpotQA development set, distractor split |
| Question set size | `100` questions |
| Train split | `60` questions |
| Validation split | `20` questions |
| Test split | `20` questions |
| Retrieval states per question | Up to `6` loops |
| Approximate step-level examples | `600` total states |

### Current repository configuration

| Aspect | Current config / docs |
|---|---|
| Dataset file | `data/hotpot_n200_seed42.gold.json` |
| Planned split | `100 train / 40 val / 60 test` |
| Config mode | `full` |

Simple English: the repository is now configured for a larger 200-question experiment, but the controller results that actually exist today were measured on the earlier 100-question PoC split.

## 3. Main Controller Performance Against Baselines

The saved controller evaluation compares four stopping policies:

- `fixed_budget`: always use all 6 loops
- `semantic_only`: stop using Stream A alone
- `heuristic`: rule-based Stream A + Stream B thresholds
- `dual_stream`: the learned PoC controller

### 3.1 Normal retrieval condition

| Controller | Test questions | Premature stopping rate | Over-retrieval rate* | Avg retrieval loops | Evidence coverage at stop | STOP precision | STOP recall | STOP F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_budget | 20 | 0.00 | 0.70 | 6.00 | 0.9208 | 0.8000 | 0.2424 | 0.3721 |
| semantic_only | 20 | 0.85 | 0.00 | 1.00 | 0.5167 | 0.5500 | 1.0000 | 0.7097 |
| heuristic | 20 | 0.00 | 0.70 | 6.00 | 0.9208 | 0.8000 | 0.2424 | 0.3721 |
| dual_stream | 20 | 0.45 | 0.30 | 2.65 | 0.8042 | 0.6437 | 0.8485 | 0.7320 |

\* Over-retrieval rate here means: stopped **after** the earliest sufficient step, divided by all test questions.

### What this means

- **Fixed budget** gets the highest coverage because it never stops early, but it uses the full retrieval budget every time.
- **Semantic-only** is very aggressive. It uses only 1 loop on average, but it stops too early on **85%** of test questions.
- **Heuristic** behaves almost the same as fixed budget in this saved run, so it did not provide a useful stopping signal.
- **Dual-stream** is the best balance in the current PoC: it cuts average loops from **6.00 to 2.65** while keeping coverage at **0.8042**, and it reduces premature stopping from **0.85** to **0.45** compared with semantic-only.

Simple English: the current PoC controller is not perfect, but it is clearly better than using the semantic score alone. It saves many retrieval steps without collapsing as badly as the semantic-only baseline.

## 4. Performance Under Different Retrieval Conditions

The saved controller was tested in three retrieval conditions:

- `normal`
- `distractor`: 20 extra irrelevant passages added
- `ranking_degraded`: some rankings shuffled with probability 0.3

### 4.1 Dual-stream controller robustness

| Condition | Premature stopping rate | Over-retrieval rate | Avg retrieval loops | Evidence coverage at stop | STOP precision | STOP recall | STOP F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| normal | 0.45 | 0.30 | 2.65 | 0.8042 | 0.6437 | 0.8485 | 0.7320 |
| distractor | 0.65 | 0.20 | 2.60 | 0.6792 | 0.5114 | 0.8824 | 0.6475 |
| ranking_degraded | 0.40 | 0.30 | 2.50 | 0.8292 | 0.6556 | 0.8676 | 0.7468 |

### What this means

- **Distractor passages hurt the current controller most**. Premature stopping rises from **0.45** to **0.65**, and evidence coverage falls from **0.8042** to **0.6792**.
- **Ranking degradation did not hurt this saved sample much**. In fact, the saved numbers are slightly better than normal, but this is only a **20-question test set**, so that difference should not be treated as strong evidence.
- The controller still stops around **2.5 to 2.6 loops** across all conditions, so its stopping behavior is fairly stable even when retrieval quality changes.

Simple English: the current PoC is more sensitive to extra irrelevant documents than to mild ranking noise.

### 4.2 All controllers across retrieval conditions

| Condition | Controller | Premature stopping rate | Avg retrieval loops | Evidence coverage at stop | STOP F1 |
|---|---|---:|---:|---:|---:|
| normal | fixed_budget | 0.00 | 6.00 | 0.9208 | 0.3721 |
| normal | semantic_only | 0.85 | 1.00 | 0.5167 | 0.7097 |
| normal | heuristic | 0.00 | 6.00 | 0.9208 | 0.3721 |
| normal | dual_stream | 0.45 | 2.65 | 0.8042 | 0.7320 |
| distractor | fixed_budget | 0.00 | 6.00 | 0.8542 | 0.3662 |
| distractor | semantic_only | 0.90 | 1.00 | 0.4667 | 0.5965 |
| distractor | heuristic | 0.00 | 6.00 | 0.8542 | 0.3662 |
| distractor | dual_stream | 0.65 | 2.60 | 0.6792 | 0.6475 |
| ranking_degraded | fixed_budget | 0.00 | 6.00 | 0.9458 | 0.3864 |
| ranking_degraded | semantic_only | 0.85 | 1.00 | 0.5167 | 0.7234 |
| ranking_degraded | heuristic | 0.00 | 6.00 | 0.9458 | 0.3864 |
| ranking_degraded | dual_stream | 0.40 | 2.50 | 0.8292 | 0.7468 |

## 5. Premature Stopping, Over-Retrieval, Retrieval Steps, And Evidence Coverage

### 5.1 Dual-stream controller summary

| Condition | Premature stops | Premature stopping rate | Over-retrieval cases | Over-retrieval rate | Avg retrieval loops | Avg unnecessary loops** | Evidence coverage at stop |
|---|---:|---:|---:|---:|---:|---:|---:|
| normal | 9 / 20 | 0.45 | 6 / 20 | 0.30 | 2.65 | 0.625 | 0.8042 |
| distractor | 13 / 20 | 0.65 | 4 / 20 | 0.20 | 2.60 | 0.462 | 0.6792 |
| ranking_degraded | 8 / 20 | 0.40 | 6 / 20 | 0.30 | 2.50 | 0.529 | 0.8292 |

\** `avg_unnecessary_loops` is averaged only over questions where an earliest sufficient step exists.

### What this means

- **Premature stopping** means the controller stopped early even though not all annotated evidence had been retrieved yet.
- **Over-retrieval** means the controller kept retrieving even after the evidence was already sufficient.
- **Average retrieval loops** shows efficiency: lower means cheaper retrieval.
- **Evidence coverage at stop** shows how much of the annotated supporting evidence was present when the controller stopped.

Simple English: the current controller usually stops much earlier than fixed budget, but it still often stops too soon, especially with distractors.

## 6. Performance Comparison Against Existing Baselines

### Normal condition: dual-stream vs baselines

| Comparison | Result |
|---|---|
| Dual-stream vs semantic-only premature stopping | `0.45` vs `0.85` |
| Dual-stream vs semantic-only coverage | `0.8042` vs `0.5167` |
| Dual-stream vs semantic-only avg loops | `2.65` vs `1.00` |
| Dual-stream vs fixed-budget coverage | `0.8042` vs `0.9208` |
| Dual-stream vs fixed-budget avg loops | `2.65` vs `6.00` |
| Dual-stream vs heuristic coverage | `0.8042` vs `0.9208` |
| Dual-stream vs heuristic avg loops | `2.65` vs `6.00` |

### What this means

- Against **semantic-only**, the dual-stream controller is much safer but slightly less efficient.
- Against **fixed-budget**, the dual-stream controller is much cheaper but gives up some evidence coverage.
- Against the saved **heuristic** baseline, the dual-stream controller is the only one that achieves a meaningful efficiency/coverage trade-off.

Simple English: the current PoC controller occupies the middle ground. It is much better than stopping after one loop, but it still does not match the evidence coverage of always retrieving to the limit.

## 7. Stream A Model Comparison Results

This section comes from the separate saved experiment in `experiments/stream_a_comparison/`. It compares Stream A models on the same cached retrieval states. These numbers **do not** directly replace the current deployed controller results, but they are relevant because Stream A is one of the controller inputs.

### 7.1 Test-set Stream A comparison

| Model | Deployment status | Sufficiency precision | Sufficiency recall | Sufficiency F1 | Macro F1 | False-sufficient rate | Mean latency (ms/state) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MiniLM cosine | Current saved PoC Stream A | 0.000 | 0.000 | 0.000 | 0.310 | 0.000 | 23.0 | 538.9 |
| DeBERTa non-oracle | Candidate replacement | 0.667 | 0.242 | 0.356 | 0.484 | 0.148 | 603.4 | 1184.5 |
| DeBERTa oracle | Diagnostic only, not deployable | 0.769 | 0.152 | 0.253 | 0.443 | 0.056 | 145.0 | 1184.5 |
| Qwen2.5-0.5B | Candidate replacement | 0.273 | 0.045 | 0.078 | 0.321 | 0.148 | 1189.3 | 2321.1 |

### What this means

- **MiniLM cosine is fast**, but in this saved experiment it failed to identify sufficient states usefully at the chosen threshold.
- **DeBERTa non-oracle** is the strongest realistic replacement among the tested Stream A options.
- **DeBERTa oracle** looks safer on false-sufficient rate, but it uses the gold answer and is therefore **not a real deployment option**.
- **Qwen** is the most expensive and was still weak on sufficiency recall.

Simple English: if Stream A is upgraded later, the saved evidence in this repository points to **DeBERTa non-oracle** as the most promising next option, not the current MiniLM cosine score.

## 8. Computational Cost And Execution Time

### 8.1 Saved controller-side cost

These are the measured **policy inference times** saved in the controller metric JSONs. They are tiny because evaluation uses **offline replay with precomputed trajectories and saved Stream A/B annotations**.

| Controller | Condition | Avg policy inference time per question (ms) |
|---|---|---:|
| dual_stream | normal | 0.110 |
| dual_stream | distractor | 0.110 |
| dual_stream | ranking_degraded | 0.096 |
| semantic_only | normal | 0.001 |
| heuristic | normal | 0.003 |
| fixed_budget | normal | 0.0004 |

Simple English: the saved controller decision itself is very cheap. The real cost in practice would come mostly from retrieval and Stream A scoring, not from the logistic regression classifier.

### 8.2 Saved model/training cost

| Item | Saved measurement |
|---|---:|
| Logistic regression training time | `0.099 s` |
| Validation-selected threshold | `0.35` |
| Train examples | `360` step-level examples |
| Validation examples | `120` step-level examples |

### 8.3 Saved Stream A model costs

| Model | Load time (s) | Mean latency (ms/state) | Peak RSS (MB) | RSS increase (MB) |
|---|---:|---:|---:|---:|
| MiniLM cosine | 0.4 | 23.0 | 538.9 | 285.7 |
| DeBERTa non-oracle | 0.5 | 603.4 | 1184.5 | 584.3 |
| DeBERTa oracle | 0.5 | 145.0 | 1184.5 | 584.3 |
| Qwen2.5-0.5B | 3.8 | 1189.3 | 2321.1 | 1490.3 |

### Unavailable or unmeasured cost metrics

| Metric | Status |
|---|---|
| End-to-end wall-clock time for the full PoC run | Not saved in a final summary artifact |
| Retrieval latency per loop | Not reported in the saved metrics |
| End-to-end CPU time per question | Not reported |
| GPU cost | Not applicable for the saved PoC runs |
| Answer generation cost | Not applicable because answer generation is not implemented |

## 9. Unavailable Or Unmeasured Metrics

The following user-requested items are either unavailable or only partially available in the repository:

| Metric | Status |
|---|---|
| Answer accuracy | **Unavailable**. The repository explicitly states that no answer generation stage is implemented. |
| Precision / recall / F1 at question-answer level | **Unavailable**. Only step-level STOP/CONTINUE metrics are saved for the controller. |
| Full 200-question controller results | **Unavailable** in saved artifacts. The repo is configured for 200 questions, but the saved official controller outputs are from the earlier 100-question run. |
| Live-system efficiency gains from early stopping | **Unavailable** because evaluation uses offline replay; stopping early does not alter future retrieval. |

## 10. Current Strengths, Weaknesses, And Limitations

### Strengths

- The architecture is **modular**: Stream A can be replaced without rewriting the controller.
- The dual-stream controller clearly outperforms the saved **semantic-only baseline**.
- The current controller achieves a **meaningful efficiency/coverage trade-off**.
- The PoC is **CPU-friendly** and lightweight.

### Weaknesses

- The current saved Stream A signal is **MiniLM cosine similarity**, which is a weak proxy for evidence sufficiency.
- Premature stopping is still high: **45%** in normal retrieval and **65%** with distractors.
- The heuristic baseline did not work well in the saved run.
- Some Stream B features have limited practical value in the saved setup, especially when retrieval rarely repeats documents.

### Limitations

- The official saved controller results are based on a **small 20-question test split**, so variance is high.
- Retrieval is **closed-corpus**, not open-web or full-Wikipedia retrieval.
- The evaluation label is **supporting-fact coverage**, not actual answer correctness.
- The evaluation is **offline replay**, so it likely underestimates the real system-level benefit of early stopping.
- The repository still lacks a saved benchmark against **HALT** or any large-model stopping method.

Simple English: the current PoC is a useful baseline and shows the idea is promising, but it is still an early-stage research prototype rather than a strong final system.

## Bottom-Line Summary

Based on the saved results in this repository, the **current PoC dual-stream controller** is the best available stopping policy in the project so far. On the saved normal-condition test split, it reduces premature stopping from **0.85** to **0.45** compared with semantic-only, while cutting average retrieval from **6.0** loops to **2.65** compared with fixed-budget retrieval.

The main current weakness is **Stream A**. The separate Stream A comparison experiment shows that the deployed MiniLM cosine score is weak, while **DeBERTa non-oracle** looks like the most promising replacement among tested alternatives. The biggest robustness problem is **distractor-heavy retrieval**, where premature stopping rises to **0.65** and evidence coverage drops to **0.6792**.
`