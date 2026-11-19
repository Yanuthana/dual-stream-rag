# Stream A evidence-sufficiency comparison (smoke test — not the official result)

## 1. Objective

Compare three lightweight Stream A methods on the same cached HotpotQA BM25 trajectories: MiniLM cosine similarity, DeBERTa NLI, and Qwen2.5-0.5B-Instruct. The question is which method best identifies incomplete and complete multi-hop evidence. Stream B and the logistic regression stopping controller are not part of this comparison.

## 2. Existing PoC limitation

The current Stream A score encodes the question and the accumulated evidence with `sentence-transformers/all-MiniLM-L6-v2`, takes cosine similarity, and maps it from [-1, 1] to [0, 1]. That number measures topical similarity. Evidence can be topically close and still miss a hop, so a high score is not evidence sufficiency.

## 3. Candidate models

- **MiniLM baseline.** Uncached call to the existing cosine implementation. The gold answer is not an input.
- **DeBERTa oracle NLI.** `cross-encoder/nli-deberta-v3-small` scores whether the evidence entails a declarative hypothesis built from the gold answer. This run is oracle-answer-conditioned. It is not a deployment result, because a real stopper does not know the answer.
- **DeBERTa non-oracle NLI.** The same model scores hypotheses built from up to four answer spans taken out of the retrieved evidence. The decision score is the maximum entailment probability. The gold answer is not an input. Entailment is not treated as a calibrated sufficiency probability; a validation threshold turns it into a label.
- **Qwen2.5-0.5B-Instruct.** Categorical labels SUFFICIENT, INSUFFICIENT, and UNCERTAIN, from the question and the evidence only. Outputs that are not a valid label are recorded as invalid and are not treated as SUFFICIENT.

## 4. Dataset preparation

Dataset file: `/Users/yanu/Desktop/FYP/hallt/dual-stream-rag/data/hotpot_n100_seed42.gold.json` (sha256 `3fcdb4fbc9487aadf8b5ca5619221e2420e489c63f60b03f02c430689b176da2`). 100-question distractor-sample from the HotpotQA development set, seed 42, file hotpot_n100_seed42.gold.json.

Coverage labels come from HotpotQA supporting-fact annotations: SUFFICIENT means every annotated supporting sentence is in the accumulated evidence, and INSUFFICIENT means at least one is missing. These labels are a proxy, not semantic answerability and not answer correctness. The original class counts are reported without resampling.

Class distribution: `{"overall": {"INSUFFICIENT": 35, "SUFFICIENT": 25}, "by_split": {"smoke_test": {"INSUFFICIENT": 22, "SUFFICIENT": 14}, "smoke_val": {"SUFFICIENT": 11, "INSUFFICIENT": 13}}, "n_questions_by_split": {"smoke_test": 6, "smoke_val": 4}, "n_examples": 60, "n_truncation_hides_support": 4}`.

Questions with an unsupported oracle hypothesis: ['5adcdf455542994ed6169c11'].

Evidence states whose supporting sentence is outside the shared 2048-character prefix: 4.

## 5. Evaluation methodology

Retrieval is the cached normal-condition BM25 trajectory (`/Users/yanu/Desktop/FYP/hallt/dual-stream-rag/outputs/trajectories/normal/trajectories.jsonl`): top 3 unseen sentences per step, at most 6 steps, follow-up strategy `entity_augmented`. The same states are scored for every model. Retrieval was not rerun.

Splits are by question id. Thresholds for MiniLM and both DeBERTa runs are chosen on the validation split only, by maximising SUFFICIENT-class F1 among cutoffs whose validation false-sufficient rate is at most 0.25. If no cutoff meets the cap, the minimum false-sufficient rate is used. Qwen has no numeric threshold. The test split is not used to choose thresholds. UNCERTAIN and invalid Qwen outputs map to CONTINUE in the stop/continue view and stay distinct in the categorical view.

False-sufficient rate = (insufficient states predicted SUFFICIENT) / (all insufficient states). MiniLM latencies are uncached. DeBERTa non-oracle latency includes every candidate forward pass used for that state. Model load time is reported separately from per-state latency.

Chosen thresholds: `{"minilm": {"threshold": 0.95, "selection_rule": "maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25", "validation_sufficient_f1": 0.0, "validation_false_sufficient_rate": 0.0}, "deberta_oracle": {"threshold": 0.95, "selection_rule": "maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25", "validation_sufficient_f1": 0.16666666666666669, "validation_false_sufficient_rate": 0.0}, "deberta_non_oracle": {"threshold": 0.1, "selection_rule": "maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25", "validation_sufficient_f1": 0.4705882352941177, "validation_false_sufficient_rate": 0.15384615384615385}, "qwen": {"threshold": null, "selection_rule": "Qwen emits categorical labels. No numeric threshold is fit. UNCERTAIN and invalid outputs are not mapped to SUFFICIENT.", "validation_sufficient_f1": null, "validation_false_sufficient_rate": null}}`.

## 6. Quantitative results

This file is a smoke test. Do not use these numbers as the controlled comparison.

Primary table: held-out test states, stop/continue view (only an explicit SUFFICIENT prediction is STOP). Oracle NLI is shown for diagnosis and is not a deployment score.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 18 | 0.364 | 0.667 | 0.471 | 0.526 | 0.498 | 0.583 | [0.500, 0.667] |
| deberta_oracle | 30 | 1.000 | 0.300 | 0.462 | 0.851 | 0.656 | 0.000 | [0.000, 0.000] |
| minilm | 36 | 0.000 | 0.000 | 0.000 | 0.759 | 0.379 | 0.000 | [0.000, 0.000] |
| qwen | 36 | 0.000 | 0.000 | 0.000 | 0.691 | 0.345 | 0.136 | [0.000, 0.375] |

Same states as the oracle hypotheses (questions whose gold answer could be turned into a declarative sentence). MiniLM and Qwen numbers in this table are restricted to those states.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 18 | 0.364 | 0.667 | 0.471 | 0.526 | 0.498 | 0.583 | [0.500, 0.667] |
| deberta_oracle | 30 | 1.000 | 0.300 | 0.462 | 0.851 | 0.656 | 0.000 | [0.000, 0.000] |
| minilm | 30 | 0.000 | 0.000 | 0.000 | 0.800 | 0.400 | 0.000 | [0.000, 0.000] |
| qwen | 30 | 0.000 | 0.000 | 0.000 | 0.723 | 0.362 | 0.150 | [0.000, 0.409] |

Deployment models on the states that MiniLM, non-oracle DeBERTa, and Qwen all scored.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 18 | 0.364 | 0.667 | 0.471 | 0.526 | 0.498 | 0.583 | [0.500, 0.667] |
| minilm | 18 | 0.000 | 0.000 | 0.000 | 0.800 | 0.400 | 0.000 | [0.000, 0.000] |
| qwen | 18 | 0.000 | 0.000 | 0.000 | 0.667 | 0.333 | 0.250 | [0.000, 0.500] |

Qwen categorical view on the test split. UNCERTAIN is not counted as a correct INSUFFICIENT prediction and is not counted as SUFFICIENT.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| qwen | 36 | 0.000 | 0.000 | 0.000 | 0.691 | 0.345 | 0.136 | [0.000, 0.375] |

## 7. Latency and memory

Latency is wall time per evidence state after the model is loaded, on the test stop/continue rows that the model actually scored. Peak memory is process RSS during that model's stage. The increase over RSS before the load is the more comparable model cost, because the Python process has a baseline. No GPU was required; CUDA is used only when `torch.cuda.is_available()` is true.

| Model | Mean ms | Median ms | P95 ms | Peak RSS MB | RSS increase MB | Params | Invalid rate | Load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deberta_non_oracle | 613.4 | 614.6 | 922.2 | 1155.9 | 915.2 | 141897219 | 0.000 | 0.6 |
| deberta_oracle | 158.1 | 174.5 | 222.0 | 1155.9 | 915.2 | 141897219 | 0.000 | 0.6 |
| minilm | 61.6 | 22.7 | 70.7 | 541.5 | 300.6 | 22713216 | 0.000 | 0.7 |
| qwen | 1225.4 | 1257.8 | 1413.1 | 2365.3 | 2123.5 | 494032768 | 0.000 | 3.6 |

Hardware: `{"platform": "macOS-26.5.1-arm64-arm-64bit", "processor": "Apple M1", "machine": "arm64", "python": "3.10.7", "cuda_available": false, "cuda_device": null, "torch": "2.14.1"}`.

Stage metadata: `{"minilm": {"load_time_s": 0.6745743339997716, "parameter_count": 22713216, "revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf", "rss_before_load_mb": 240.84375, "rss_after_load_mb": 387.625, "rss_peak_mb": 541.453125, "memory_increase_mb": 300.609375, "runtime_s": 7.663587584000197, "device": "cpu", "scoring_mode": "cosine_similarity_fallback"}, "deberta": {"load_time_s": 0.6322312089996558, "parameter_count": 141897219, "revision": "fa2804872c3b4bd748f38c0185cc85775361e735", "rss_before_load_mb": 240.71875, "rss_after_load_mb": 1082.109375, "rss_peak_mb": 1155.921875, "memory_increase_mb": 915.203125, "runtime_s": 38.612986416999775, "device": "cpu", "label2id": {"contradiction": 0, "entailment": 1, "neutral": 2}, "snapshot": "/Users/yanu/Desktop/FYP/hallt/dual-stream-rag/data/hf_cache/models--cross-encoder--nli-deberta-v3-small/snapshots/fa2804872c3b4bd748f38c0185cc85775361e735"}, "qwen": {"load_time_s": 3.5657550000014453, "parameter_count": 494032768, "revision": "7ae557604adf67be50417f59c2c2f167def9a775", "rss_before_load_mb": 241.765625, "rss_after_load_mb": 2199.578125, "rss_peak_mb": 2365.296875, "memory_increase_mb": 2123.53125, "runtime_s": 79.09456095899986, "device": "cpu"}}`.

## 8. Error analysis

Test-split error counts by category: `{"deberta_non_oracle|false_insufficient": 2, "deberta_oracle|false_insufficient": 7, "minilm|false_insufficient": 14, "qwen|false_insufficient": 14, "deberta_non_oracle|false_sufficient": 7, "qwen|false_sufficient": 3, "minilm|minilm_high_similarity_incomplete": 22, "deberta_non_oracle|nli_incorrect_entailment": 27, "deberta_oracle|nli_incorrect_entailment": 13, "qwen|qwen_incorrect_or_invalid": 17}`.

False sufficient means the model said SUFFICIENT while at least one annotated supporting fact was still missing. That is the failure that would stop retrieval early. MiniLM high-similarity rows are incomplete states whose normalised cosine is at least 0.7, whether or not the validation threshold also fired. NLI rows include an entailment probability of at least 0.5 on incomplete evidence, a thresholded mistake, or an unsupported hypothesis. Qwen rows include wrong labels and invalid text.

- **deberta_non_oracle / false_insufficient** (`5ab941c2554299743d22ea88` step 4). Question: What is the pen name of author Carolyn Janice Cherry, who wrote the Fortress Series? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['The Fortress Series', 0], ['C. J. Cherryh', 0]]. deberta_non_oracle predicted INSUFFICIENT.
- **deberta_oracle / false_insufficient** (`5ab6087a554299110f2199be` step 2). Question: Do both Korematsu v. United States and Chaplinsky v. New Hampshire cases regard the rights of U. S. citizens? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Korematsu v. United States', 0], ['Chaplinsky v. New Hampshire', 0]]. The shared 2048-character evidence prefix omits at least one supporting sentence that is present in the full accumulated evidence. deberta_oracle predicted INSUFFICIENT.
- **minilm / false_insufficient** (`5ab6087a554299110f2199be` step 2). Question: Do both Korematsu v. United States and Chaplinsky v. New Hampshire cases regard the rights of U. S. citizens? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Korematsu v. United States', 0], ['Chaplinsky v. New Hampshire', 0]]. The shared 2048-character evidence prefix omits at least one supporting sentence that is present in the full accumulated evidence. minilm predicted INSUFFICIENT.
- **qwen / false_insufficient** (`5ab6087a554299110f2199be` step 2). Question: Do both Korematsu v. United States and Chaplinsky v. New Hampshire cases regard the rights of U. S. citizens? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Korematsu v. United States', 0], ['Chaplinsky v. New Hampshire', 0]]. The shared 2048-character evidence prefix omits at least one supporting sentence that is present in the full accumulated evidence. qwen predicted INSUFFICIENT.
- **deberta_non_oracle / false_sufficient** (`5a808c215542995d8a8ddf90` step 3). Question: Who's fifth album and debut single are Startin' Fires and Austin respectively? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Blake Shelton', 0]]. deberta_non_oracle predicted SUFFICIENT.
- **qwen / false_sufficient** (`5a808c215542995d8a8ddf90` step 0). Question: Who's fifth album and debut single are Startin' Fires and Austin respectively? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Blake Shelton', 0], ['Blake Shelton', 1]]. qwen predicted SUFFICIENT.
- **minilm / minilm_high_similarity_incomplete** (`5a808c215542995d8a8ddf90` step 0). Question: Who's fifth album and debut single are Startin' Fires and Austin respectively? Expected INSUFFICIENT, predicted INSUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Blake Shelton', 0], ['Blake Shelton', 1]]. MiniLM normalised cosine is 0.838, which is topical similarity on evidence that is still missing at least one supporting fact.
- **deberta_non_oracle / nli_incorrect_entailment** (`5a808c215542995d8a8ddf90` step 3). Question: Who's fifth album and debut single are Startin' Fires and Austin respectively? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Blake Shelton', 0]]. deberta_non_oracle predicted SUFFICIENT. Oracle or candidate hypothesis: February 2009 's fifth album and debut single are Startin ' Fires and Austin respectively. Entailment=0.8150294195983175, contradiction=0.04319238678900192, neutral=0.14177819361268074.
- **deberta_oracle / nli_incorrect_entailment** (`5ab6087a554299110f2199be` step 2). Question: Do both Korematsu v. United States and Chaplinsky v. New Hampshire cases regard the rights of U. S. citizens? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Korematsu v. United States', 0], ['Chaplinsky v. New Hampshire', 0]]. The shared 2048-character evidence prefix omits at least one supporting sentence that is present in the full accumulated evidence. deberta_oracle predicted INSUFFICIENT. Oracle or candidate hypothesis: Both Korematsu v. United States and Chaplinsky v. New Hampshire cases do regard the rights of U. S. citizens. Entailment=0.0048071792300802595, contradiction=0.025670679630040594, neutral=0.9695221411398791.
- **qwen / qwen_incorrect_or_invalid** (`5a808c215542995d8a8ddf90` step 0). Question: Who's fifth album and debut single are Startin' Fires and Austin respectively? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Blake Shelton', 0], ['Blake Shelton', 1]]. qwen predicted SUFFICIENT. Raw output: '{"label": "SUFFICIENT"}'. UNCERTAIN is kept as its own label and is not counted as SUFFICIENT.

### Manual semantic review

No manual semantic-sufficiency review file was present when this report was generated.

## 9. Limitations and threats to validity

- Supporting-fact coverage is not semantic sufficiency. A state can contain every annotated sentence and still be awkward to answer, or can be answerable from a partial chain the annotators did not mark.
- The corpus is a 100-question HotpotQA distractor sample with a closed per-question BM25 index. Results do not transfer automatically to open Wikipedia retrieval.
- The official test split has 6 questions. Steps from the same question are correlated. Bootstrap intervals resample whole questions.
- Oracle NLI sees the gold answer inside the hypothesis. A high oracle score does not mean DeBERTa can judge sufficiency when the answer is unknown.
- Non-oracle NLI takes the best entailment among a few evidence spans. It can assign a high score to a wrong candidate, and it can miss the true answer when that span is not among the four candidates.
- DeBERTa was trained on single-sentence NLI, not multi-hop sufficiency. The hypothesis converter failed on the question ids listed above; those states are excluded from the NLI metrics rather than filled in.
- Qwen's label is not a probability. Invalid outputs are excluded from the SUFFICIENT class but still count as not-stop in the binary view.
- All models see the first 2048 characters of the accumulated evidence, matching the current MiniLM truncation. A supporting sentence past that prefix is invisible to every model while the coverage label still uses the full text. Those states are counted in the config.
- Latency is batch size 1 on the machine recorded below. A batched MiniLM deployment would be faster than the unbatched timing used here for a fair per-state comparison. Production MiniLM cache hits were not used.
- No answer-generation metric is reported. Evidence coverage and answer exact match are different outcomes.

## 10. Recommended Stream A model

These figures are from the smoke test and are not the controlled comparison. Deployment recommendation: `deberta_non_oracle`. Oracle-answer-conditioned DeBERTa is excluded because it uses the gold answer. These models predicted SUFFICIENT on fewer than 15% of truly sufficient test states, so their false-sufficient rate is not a useful win: ['minilm', 'qwen']. `deberta_non_oracle` has test false-sufficient rate 0.583, SUFFICIENT F1 0.471, mean latency 613.411 ms, and peak RSS 1155.922 MB. The priority order is false-sufficient rate, then SUFFICIENT F1, then latency. Overall accuracy alone is not the selection rule.

### Integration plan

A later integration can score the accumulated evidence with DeBERTa against hypotheses built from evidence-only candidates, and pass the maximum entailment probability in place of the cosine score. That probability is still not a calibrated sufficiency probability. Leave Stream B's features unchanged. Replace only the scalar that currently comes from MiniLM cosine, then refit the logistic regression and its validation threshold, because the new score is on a different scale. Do not feed gold answers or supporting-fact ids into the controller.

This experiment does not modify Stream B or the production classifier.

## Reproduction

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python -m spacy download en_core_web_sm
```

```bash
python experiments/stream_a_comparison/run_comparison.py --profile smoke
```

```bash
python experiments/stream_a_comparison/run_comparison.py --profile full
```

```bash
python experiments/stream_a_comparison/tests/test_stream_a_eval.py
```
