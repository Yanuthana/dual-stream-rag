# Stream A comparison with Nano-JEV v1.0

## 1. Objective

Add **Nano-JEV v1.0** (`sdmlai/nano-jev`) as a local, free evidence-sufficiency candidate and compare it with the previously saved MiniLM, DeBERTa non-oracle, and Qwen2.5-0.5B results. The production controller, Stream A/B, and previous experiment files were not modified.

## 2. Model and configuration

- Repo/tag: `sdmlai/nano-jev@v1.0`
- Package: `nano-jev` 1.0.1
- Decision: `sufficient` → score = calibrated P(yes)
- Template: `Does the context contain enough information to answer: {query}`
- Max input length: 512 tokens
- Device: `cpu`
- Temperatures: `{"grounded": 1.3809279203414917, "relevance": 1.2952309846878052, "sufficient": 1.3471229076385498}`
- Paid API / cloud: **no** (local weights only; API cost `$0`)

Decision threshold `0.85` selected on **normal validation only** (maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25). Validation SUFFICIENT F1=0.450, false-sufficient rate=0.244.

## 3. Dataset and splits

Same cached HotpotQA BM25 trajectories and the frozen 60/20/20 question ids from `experiments/stream_a_comparison/dataset_manifest.json`. Current `data/splits.json` (100/40/60) was **not** used for this comparison.

Question counts by split: `{"val": 20, "train": 60, "test": 20}` (question ids are listed in `dataset_manifest.json` / `experiment_config.json`).

## 4. Contamination audit

Nano-JEV was trained on HotpotQA distractor **train** questions and calibrated/tested on HotpotQA **validation** halves.

- Overlap with Nano-JEV training set: **0**
- Overlap with Nano-JEV calib or in-distribution test: **13**
- Our official test questions in that overlap: **1**

Simple English: Nano-JEV never trained on our exact questions, but a few of our questions sit in the HotpotQA validation slice Nano-JEV used for calibration/reporting. That is a soft contamination risk for optimism, not a hard training leak. A sensitivity metric excluding those ids is included below.

## 5. 512-token limit handling

Nano-JEV truncates the evidence side at 512 tokens. This experiment does **not** silently accept right-truncation of later passages. Passages are packed as `[i] title: text` and, when over budget, shortened **proportionally** (balanced truncation). Every state records whether truncation happened and whether a supporting-fact string was removed.

| Condition | States | Truncated | Truncation rate | Support hidden after truncation |
|---|---:|---:|---:|---:|
| normal | 600 | 246 | 0.410 | 246 |
| distractor | 600 | 250 | 0.417 | 242 |
| ranking_degraded | 600 | 244 | 0.407 | 244 |

## 6. Normal-condition comparison

Held-out test states, stop/continue view. MiniLM / DeBERTa non-oracle / Qwen numbers are the previously saved Stream A comparison results.

| Model | Condition | N | Suff. P | Suff. R | Suff. F1 | Macro F1 | False-suff. rate | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nano_jev | normal | 120 | 0.821 | 0.485 | 0.610 | 0.653 | 0.130 | 104.7 |
| deberta_non_oracle | normal | 120 | 0.667 | 0.242 | 0.356 | 0.484 | 0.148 | 603.4 |
| minilm | normal | 120 | 0.000 | 0.000 | 0.000 | 0.310 | 0.000 | 23.0 |
| qwen | normal | 120 | 0.273 | 0.045 | 0.078 | 0.321 | 0.148 | 1189.3 |

Nano-JEV test metrics after excluding Nano-JEV validation-overlap questions:

| Model | Condition | N | Suff. P | Suff. R | Suff. F1 | Macro F1 | False-suff. rate | Mean ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nano_jev | normal | 114 | 0.821 | 0.516 | 0.634 | 0.671 | 0.135 | 105.2 |

## 7. Robustness across retrieval conditions

Threshold frozen from normal validation. Same Nano-JEV model applied to cached distractor and ranking-degraded trajectories.

| Condition | N | Suff. P | Suff. R | Suff. F1 | Macro F1 | False-suff. rate | Trunc. rate | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| normal | 120 | 0.821 | 0.485 | 0.610 | 0.653 | 0.130 | 0.417 | 104.7 |
| distractor | 120 | 0.594 | 0.373 | 0.458 | 0.586 | 0.188 | 0.433 | 107.0 |
| ranking_degraded | 120 | 0.750 | 0.397 | 0.519 | 0.576 | 0.173 | 0.417 | 111.0 |

## 8. Latency and memory

| Model | Mean ms | Median ms | P95 ms | Peak RSS MB | Params | API cost USD |
|---|---:|---:|---:|---:|---:|---:|
| nano_jev | 104.7 | 123.6 | 146.5 | 707.8 | 33360385 | 0.0000 |
| deberta_non_oracle | 603.4 | 629.3 | 931.0 | 1184.5 | 141897219 | 0.0000 |
| minilm | 23.0 | 22.5 | 32.6 | 538.9 | 22713216 | 0.0000 |
| qwen | 1189.3 | 1212.2 | 1436.6 | 2321.1 | 494032768 | 0.0000 |

Hardware: `{"platform": "macOS-26.5.1-arm64-arm-64bit-Mach-O", "processor": "Apple M1", "machine": "arm64", "python": "3.13.5", "cuda_available": false, "torch": "2.15.0"}`.
Stage metadata: `{"nano_jev": {"load_time_s": 2.591662291999455, "parameter_count": 33360385, "version": "1.0", "repo": "sdmlai/nano-jev", "revision_requested": "v1.0", "max_length": 512, "temperatures": {"grounded": 1.3809279203414917, "relevance": 1.2952309846878052, "sufficient": 1.3471229076385498}, "device": "cpu", "rss_before_load_mb": 361.28125, "question_template": "Does the context contain enough information to answer: {query}", "options": ["yes", "no"], "instructions": "Uses Nano-JEV built-in sufficient decision. State is formatted passages `[i] title: text`. No gold answer or supporting-fact ids are provided. Score = calibrated P(yes).", "rss_after_load_mb": 694.859375, "rss_peak_mb": 707.796875, "memory_increase_mb": 346.515625, "runtime_s": 227.8081877909999}}`.

## 9. Strengths and weaknesses (simple English)

**Nano-JEV** on the normal test split: sufficiency precision 0.821, recall 0.485, F1 0.610, macro F1 0.653, false-sufficient rate 0.130, mean latency 104.7 ms.

Strengths:
- Local and free: 33.4M parameters, no paid API (cost $0).
- Explicit sufficiency decision (`sufficient`), unlike MiniLM cosine topical similarity.
- Fast on CPU relative to Qwen (104.7 ms vs 1189.3 ms).

Weaknesses:
- 512-token limit forces truncation on long multi-hop accumulations; normal truncation rate 0.410.
- Soft contamination: some PoC questions overlap Nano-JEV's HotpotQA validation calib/test halves.
- Against DeBERTa non-oracle (F1 0.356, FSR 0.148), Nano-JEV must win on the pre-specified priority order to justify replacement.
- MiniLM remains the current production Stream A feature; replacement requires a clear gain over both MiniLM and the previous best non-oracle candidate.

## 10. Recommendation

On the saved normal test split, the best eligible deployment candidate among MiniLM, DeBERTa non-oracle, Qwen, and Nano-JEV is `nano_jev` (false-sufficient rate 0.130, SUFFICIENT F1 0.610, mean latency 104.7 ms). Contamination note: 13 of the 100 PoC questions overlap Nano-JEV's HotpotQA validation calib/test halves; none overlap its training set. Nano-JEV itself: false-sufficient rate 0.130, SUFFICIENT F1 0.610, recall 0.485. Recommendation: Nano-JEV may replace MiniLM cosine as Stream A on this evidence, after refitting the controller threshold, provided the contamination sensitivity check remains consistent.

This experiment does not modify Stream B, the logistic regression controller, or any previous result files.

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install nano-jev && python -m spacy download en_core_web_sm
```

```bash
python experiments/stream_a_nano_jev/run_nano_jev.py --profile smoke
```

```bash
python experiments/stream_a_nano_jev/run_nano_jev.py --profile full
```
