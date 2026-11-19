# Stream A evidence-sufficiency comparison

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

Class distribution: `{"overall": {"INSUFFICIENT": 272, "SUFFICIENT": 328}, "by_split": {"val": {"INSUFFICIENT": 45, "SUFFICIENT": 75}, "train": {"INSUFFICIENT": 173, "SUFFICIENT": 187}, "test": {"INSUFFICIENT": 54, "SUFFICIENT": 66}}, "n_questions_by_split": {"val": 20, "train": 60, "test": 20}, "n_examples": 600, "n_truncation_hides_support": 17}`.

Questions with an unsupported oracle hypothesis: ['5a86ab7755429960ec39b6bf', '5ac238c555429951e9e684ab', '5adcdf455542994ed6169c11'].

Evidence states whose supporting sentence is outside the shared 2048-character prefix: 17.

## 5. Evaluation methodology

Retrieval is the cached normal-condition BM25 trajectory (`/Users/yanu/Desktop/FYP/hallt/dual-stream-rag/outputs/trajectories/normal/trajectories.jsonl`): top 3 unseen sentences per step, at most 6 steps, follow-up strategy `entity_augmented`. The same states are scored for every model. Retrieval was not rerun.

Splits are by question id. Thresholds for MiniLM and both DeBERTa runs are chosen on the validation split only, by maximising SUFFICIENT-class F1 among cutoffs whose validation false-sufficient rate is at most 0.25. If no cutoff meets the cap, the minimum false-sufficient rate is used. Qwen has no numeric threshold. The test split is not used to choose thresholds. UNCERTAIN and invalid Qwen outputs map to CONTINUE in the stop/continue view and stay distinct in the categorical view.

False-sufficient rate = (insufficient states predicted SUFFICIENT) / (all insufficient states). MiniLM latencies are uncached. DeBERTa non-oracle latency includes every candidate forward pass used for that state. Model load time is reported separately from per-state latency.

Chosen thresholds: `{"minilm": {"threshold": 0.95, "selection_rule": "maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25", "validation_sufficient_f1": 0.0, "validation_false_sufficient_rate": 0.0}, "deberta_oracle": {"threshold": 0.95, "selection_rule": "maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25", "validation_sufficient_f1": 0.06818181818181819, "validation_false_sufficient_rate": 0.2222222222222222}, "deberta_non_oracle": {"threshold": 0.95, "selection_rule": "maximise validation SUFFICIENT F1 among thresholds with false-sufficient rate <= 0.25", "validation_sufficient_f1": 0.09876543209876544, "validation_false_sufficient_rate": 0.17777777777777778}, "qwen": {"threshold": null, "selection_rule": "Qwen emits categorical labels. No numeric threshold is fit. UNCERTAIN and invalid outputs are not mapped to SUFFICIENT.", "validation_sufficient_f1": null, "validation_false_sufficient_rate": null}}`.

## 6. Quantitative results

Primary table: held-out test states, stop/continue view (only an explicit SUFFICIENT prediction is STOP). Oracle NLI is shown for diagnosis and is not a deployment score.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 120 | 0.667 | 0.242 | 0.356 | 0.613 | 0.484 | 0.148 | [0.063, 0.308] |
| deberta_oracle | 120 | 0.769 | 0.152 | 0.253 | 0.634 | 0.443 | 0.056 | [0.000, 0.135] |
| minilm | 120 | 0.000 | 0.000 | 0.000 | 0.621 | 0.310 | 0.000 | [0.000, 0.000] |
| qwen | 120 | 0.273 | 0.045 | 0.078 | 0.564 | 0.321 | 0.148 | [0.036, 0.283] |

Same states as the oracle hypotheses (questions whose gold answer could be turned into a declarative sentence). MiniLM and Qwen numbers in this table are restricted to those states.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 120 | 0.667 | 0.242 | 0.356 | 0.613 | 0.484 | 0.148 | [0.063, 0.308] |
| deberta_oracle | 120 | 0.769 | 0.152 | 0.253 | 0.634 | 0.443 | 0.056 | [0.000, 0.135] |
| minilm | 120 | 0.000 | 0.000 | 0.000 | 0.621 | 0.310 | 0.000 | [0.000, 0.000] |
| qwen | 120 | 0.273 | 0.045 | 0.078 | 0.564 | 0.321 | 0.148 | [0.036, 0.283] |

Deployment models on the states that MiniLM, non-oracle DeBERTa, and Qwen all scored.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 120 | 0.667 | 0.242 | 0.356 | 0.613 | 0.484 | 0.148 | [0.063, 0.308] |
| minilm | 120 | 0.000 | 0.000 | 0.000 | 0.621 | 0.310 | 0.000 | [0.000, 0.000] |
| qwen | 120 | 0.273 | 0.045 | 0.078 | 0.564 | 0.321 | 0.148 | [0.036, 0.283] |

Qwen categorical view on the test split. UNCERTAIN is not counted as a correct INSUFFICIENT prediction and is not counted as SUFFICIENT.

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| qwen | 120 | 0.273 | 0.045 | 0.078 | 0.564 | 0.321 | 0.148 | [0.036, 0.283] |

Stability check: training and test questions together, with the threshold frozen on validation. Validation questions are excluded, so this slice was not used to pick the cutoff. Steps from the same question are dependent, and the training questions were not used to fit these Stream A models (they are not trained here).

| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | False-suff. rate | FSR 95% bootstrap |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| deberta_non_oracle | 420 | 0.639 | 0.179 | 0.280 | 0.642 | 0.461 | 0.109 | [0.061, 0.166] |
| deberta_oracle | 462 | 0.760 | 0.159 | 0.263 | 0.665 | 0.464 | 0.054 | [0.021, 0.094] |
| minilm | 480 | 0.000 | 0.000 | 0.000 | 0.642 | 0.321 | 0.000 | [0.000, 0.000] |
| qwen | 480 | 0.326 | 0.055 | 0.095 | 0.596 | 0.345 | 0.128 | [0.070, 0.194] |

## 7. Latency and memory

Latency is wall time per evidence state after the model is loaded, on the test stop/continue rows that the model actually scored. Peak memory is process RSS during that model's stage. The increase over RSS before the load is the more comparable model cost, because the Python process has a baseline. No GPU was required; CUDA is used only when `torch.cuda.is_available()` is true.

| Model | Mean ms | Median ms | P95 ms | Peak RSS MB | RSS increase MB | Params | Invalid rate | Load s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| deberta_non_oracle | 603.4 | 629.3 | 931.0 | 1184.5 | 584.3 | 141897219 | 0.000 | 0.5 |
| deberta_oracle | 145.0 | 150.9 | 216.3 | 1184.5 | 584.3 | 141897219 | 0.000 | 0.5 |
| minilm | 23.0 | 22.5 | 32.6 | 538.9 | 285.7 | 22713216 | 0.000 | 0.4 |
| qwen | 1189.3 | 1212.2 | 1436.6 | 2321.1 | 1490.3 | 494032768 | 0.000 | 3.8 |

Hardware: `{"platform": "macOS-26.5.1-arm64-arm-64bit", "processor": "Apple M1", "machine": "arm64", "python": "3.10.7", "cuda_available": false, "cuda_device": null, "torch": "2.14.1"}`.

Stage metadata: `{"minilm": {"load_time_s": 0.4361768340004346, "parameter_count": 22713216, "revision": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf", "rss_before_load_mb": 253.1875, "rss_after_load_mb": 538.9375, "rss_peak_mb": 538.90625, "memory_increase_mb": 285.71875, "runtime_s": 25.210522874998787, "device": "cpu", "scoring_mode": "cosine_similarity_fallback"}, "deberta": {"load_time_s": 0.4808737500006828, "parameter_count": 141897219, "revision": "fa2804872c3b4bd748f38c0185cc85775361e735", "rss_before_load_mb": 600.234375, "rss_after_load_mb": 819.34375, "rss_peak_mb": 1184.546875, "memory_increase_mb": 584.3125, "runtime_s": 414.9109432919995, "device": "cpu", "label2id": {"contradiction": 0, "entailment": 1, "neutral": 2}, "snapshot": "/Users/yanu/Desktop/FYP/hallt/dual-stream-rag/data/hf_cache/models--cross-encoder--nli-deberta-v3-small/snapshots/fa2804872c3b4bd748f38c0185cc85775361e735"}, "qwen": {"load_time_s": 3.7970857080017595, "parameter_count": 494032768, "revision": "7ae557604adf67be50417f59c2c2f167def9a775", "rss_before_load_mb": 830.78125, "rss_after_load_mb": 2065.015625, "rss_peak_mb": 2321.0625, "memory_increase_mb": 1490.28125, "runtime_s": 744.0220276249984, "device": "cpu"}}`.

## 8. Error analysis

Test-split error counts by category: `{"deberta_non_oracle|false_insufficient": 50, "deberta_oracle|false_insufficient": 56, "minilm|false_insufficient": 66, "qwen|false_insufficient": 63, "deberta_non_oracle|false_sufficient": 8, "deberta_oracle|false_sufficient": 3, "qwen|false_sufficient": 8, "minilm|minilm_high_similarity_incomplete": 50, "deberta_non_oracle|nli_incorrect_entailment": 70, "deberta_oracle|nli_incorrect_entailment": 64, "qwen|qwen_incorrect_or_invalid": 71}`.

False sufficient means the model said SUFFICIENT while at least one annotated supporting fact was still missing. That is the failure that would stop retrieval early. MiniLM high-similarity rows are incomplete states whose normalised cosine is at least 0.7, whether or not the validation threshold also fired. NLI rows include an entailment probability of at least 0.5 on incomplete evidence, a thresholded mistake, or an unsupported hypothesis. Qwen rows include wrong labels and invalid text.

- **deberta_non_oracle / false_insufficient** (`5a7796e05542992a6e59df0f` step 2). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (train)', 1], ['Huis Ten Bosch (theme park)', 0]]. deberta_non_oracle predicted INSUFFICIENT.
- **deberta_oracle / false_insufficient** (`5a7796e05542992a6e59df0f` step 1). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (train)', 1], ['Huis Ten Bosch (theme park)', 0]]. deberta_oracle predicted INSUFFICIENT.
- **minilm / false_insufficient** (`5a7796e05542992a6e59df0f` step 1). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (train)', 1], ['Huis Ten Bosch (theme park)', 0]]. minilm predicted INSUFFICIENT.
- **qwen / false_insufficient** (`5a7796e05542992a6e59df0f` step 1). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (train)', 1], ['Huis Ten Bosch (theme park)', 0]]. qwen predicted INSUFFICIENT.
- **deberta_non_oracle / false_sufficient** (`5a7796e05542992a6e59df0f` step 0). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (theme park)', 0]]. deberta_non_oracle predicted SUFFICIENT.
- **deberta_oracle / false_sufficient** (`5a8ed10b5542995085b374a0` step 0). Question: Olivia DeJonge starred in an American horror film directed by Shyamalan called what Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Olivia DeJonge', 0]]. deberta_oracle predicted SUFFICIENT.
- **qwen / false_sufficient** (`5a7b68525542997c3ec97151` step 0). Question: What band has been around longer, Mazzy Star of Pendragon? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Mazzy Star', 0]]. qwen predicted SUFFICIENT.
- **minilm / minilm_high_similarity_incomplete** (`5a7796e05542992a6e59df0f` step 0). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected INSUFFICIENT, predicted INSUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (theme park)', 0]]. MiniLM normalised cosine is 0.766, which is topical similarity on evidence that is still missing at least one supporting fact.
- **deberta_non_oracle / nli_incorrect_entailment** (`5a7796e05542992a6e59df0f` step 0). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected INSUFFICIENT, predicted SUFFICIENT. The coverage label is INSUFFICIENT because these annotated supporting facts are absent from the accumulated evidence: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (theme park)', 0]]. deberta_non_oracle predicted SUFFICIENT. Oracle or candidate hypothesis: The theme park served by the Huis Ten Bosch train service themed is on Sasebo. Entailment=0.9698508229918552, contradiction=0.012577371564441718, neutral=0.017571805443703216.
- **deberta_oracle / nli_incorrect_entailment** (`5a7796e05542992a6e59df0f` step 1). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (train)', 1], ['Huis Ten Bosch (theme park)', 0]]. deberta_oracle predicted INSUFFICIENT. Oracle or candidate hypothesis: The theme park served by the Huis Ten Bosch train service themed is on Netherlands. Entailment=0.3486152286805762, contradiction=0.24447853789322394, neutral=0.4069062334261999.
- **qwen / qwen_incorrect_or_invalid** (`5a7796e05542992a6e59df0f` step 1). Question: What country is the theme park served by the Huis Ten Bosch train service themed on? Expected SUFFICIENT, predicted INSUFFICIENT. The coverage label is SUFFICIENT because every annotated supporting fact is present: [['Huis Ten Bosch (train)', 0], ['Huis Ten Bosch (train)', 1], ['Huis Ten Bosch (theme park)', 0]]. qwen predicted INSUFFICIENT. Raw output: '{"label": "INSUFFICIENT"}'. UNCERTAIN is kept as its own label and is not counted as SUFFICIENT.

### Manual semantic review

A separate manual label asks whether the retrieved text is actually enough to answer the question, which can disagree with supporting-fact coverage. Those judgments are in `manual_semantic_review.csv` and are not used as the official metric.

- `5ab959905542996be2020497` step 0: coverage SUFFICIENT, manual semantic label SUFFICIENT. Pontiac 2+2 is called the big brother of the Pontiac GTO, and the GTO sentence says Pontiac built it from 1964 to 1974. The gold answer is stated. Both DeBERTa runs predicted SUFFICIENT. MiniLM scored 0.945, under the 0.95 cutoff, and Qwen predicted INSUFFICIENT.
- `5a7b68525542997c3ec97151` step 2: coverage SUFFICIENT, manual semantic label SUFFICIENT. Pendragon is dated 1978 and Mazzy Star is dated 1989, so Pendragon has been around longer. Coverage and the text agree. MiniLM, both DeBERTa runs, and Qwen all predicted INSUFFICIENT.
- `5a7b68525542997c3ec97151` step 0: coverage INSUFFICIENT, manual semantic label INSUFFICIENT. Only Pendragon's 1978 date is present. Mazzy Star's formation year is missing, so the comparison cannot be made. Qwen predicted SUFFICIENT. MiniLM's cosine was 0.775, which is high topical similarity on incomplete evidence, but the 0.95 cutoff kept the label INSUFFICIENT.
- `5a7796e05542992a6e59df0f` step 1: coverage SUFFICIENT, manual semantic label SUFFICIENT. The theme-park sentence says Huis Ten Bosch recreates the Netherlands. The country is stated. Non-oracle DeBERTa predicted SUFFICIENT. Oracle entailment was 0.349 for the ungrammatical hypothesis 'themed is on Netherlands', so the 0.95 cutoff labeled it INSUFFICIENT. Qwen and MiniLM also predicted INSUFFICIENT.
- `5a7796e05542992a6e59df0f` step 0: coverage INSUFFICIENT, manual semantic label INSUFFICIENT. The retrieved sentences mention the Huis Ten Bosch station in Sasebo and do not say the park is themed on the Netherlands. Non-oracle DeBERTa predicted SUFFICIENT with entailment 0.970 for a candidate hypothesis that put Sasebo in the answer position.
- `5a8d12ca5542994ba4e3dbe2` step 1: coverage SUFFICIENT, manual semantic label SUFFICIENT. The Fly540 sentence says the airline is based in Nairobi, Kenya. The city is stated. Oracle entailment was 0.647 and non-oracle entailment was 0.772, both below 0.95, so every model predicted INSUFFICIENT.
- `5a8d12ca5542994ba4e3dbe2` step 0: coverage INSUFFICIENT, manual semantic label INSUFFICIENT. Fastjet Tanzania is linked to Fly540, but no sentence gives Fly540's city. Non-oracle DeBERTa predicted SUFFICIENT with entailment 0.994. Oracle entailment was 0.004.
- `5a8ed10b5542995085b374a0` step 0: coverage INSUFFICIENT, manual semantic label SUFFICIENT. Coverage is INSUFFICIENT because Olivia DeJonge's biography sentence is missing. The film sentence already says The Visit is a 2015 American horror film directed by M. Night Shyamalan and starring Olivia DeJonge, so the question is answerable. Both DeBERTa runs predicted SUFFICIENT. This is a coverage-proxy miss, not a premature-stop error.
- `5a8ed10b5542995085b374a0` step 1: coverage SUFFICIENT, manual semantic label SUFFICIENT. The same film sentence is still present, and the biography sentence has arrived. Extra Shyamalan films were also retrieved. Oracle entailment fell to 0.879, below 0.95, so the oracle label flipped to INSUFFICIENT. Non-oracle stayed SUFFICIENT at 0.951.
- `5ae5cf625542996de7b71a22` step 1: coverage INSUFFICIENT, manual semantic label SUFFICIENT. Coverage is INSUFFICIENT because Colt McCoy's college-football sentence is missing. The visible text already says Case McCoy was a quarterback for the University of Texas Longhorns and refers to Colt McCoy of the Texas Longhorns. Oracle predicted SUFFICIENT. The coverage false-sufficient count treats that prediction as an error.
- `5ab985eb554299131ca42360` step 3: coverage SUFFICIENT, manual semantic label INSUFFICIENT. Coverage is SUFFICIENT because the Greyia sentence 'It contains three species:' is in the accumulated text. In the concatenation that pronoun is not attached to Greyia, and many other sentences say a genus contains some other number of species. Calibanus is explicitly two species. A reader cannot reliably attribute the count of three to Greyia.
- `5ab985eb554299131ca42360` step 0: coverage INSUFFICIENT, manual semantic label INSUFFICIENT. Greyia's species count is absent. Calibanus is two species, and a separate sentence says another genus contains 145 species. Qwen predicted SUFFICIENT.
- `5a8810485542997e5c09a590` step 0: coverage SUFFICIENT, manual semantic label UNCERTAIN. The gold sentence says the airport handled over 1.6 million passengers in 2016, and an earlier sentence places Rotterdam The Hague Airport next to the A13. Another retrieved sentence says the airport handled 140,077 passengers in 2016. The answer string is present, but the two counts conflict. Both DeBERTa runs and Qwen predicted SUFFICIENT.
- `5a77e96c5542995d8318132d` step 5: coverage SUFFICIENT, manual semantic label INSUFFICIENT. Coverage is SUFFICIENT on the full accumulation, but one supporting sentence falls outside the shared 2048-character prefix. The Dolphins sentence inside the prefix is 'It is the home stadium of the Miami Dolphins' and does not name Joe Robbie Stadium or Hard Rock Stadium. The prefix does not reliably tie Super Bowl XXIX to the Dolphins' home stadium.
- `5a86578755429960ec39b668` step 5: coverage SUFFICIENT, manual semantic label UNCERTAIN. The full InBev sentence says the 2008 acquisition of Anheuser-Busch formed Anheuser-Busch InBev. The shared prefix cuts that sentence at 'formed Anheu'. Anheuser-Busch and 2008 are visible, but the acquirer is the unresolved pronoun 'It'. All four models predicted INSUFFICIENT.
- `5ab6aa4c55429953192ad359` step 5: coverage INSUFFICIENT, manual semantic label INSUFFICIENT. After six loops the nickname Kitty Hawk is still absent. Stuart Roosa is identified as Apollo 14 Command Module Pilot, which is not the nickname. All four models predicted INSUFFICIENT. Coverage never became SUFFICIENT for this question.
- `5ae588cb55429960a22e0300` step 0: coverage INSUFFICIENT, manual semantic label INSUFFICIENT. Neither annotated supporting sentence has been retrieved. A nearby sentence says a plant can be found across the globe, but that sentence is not the Chaerophyllum supporting fact. Qwen predicted SUFFICIENT.

## 9. Limitations and threats to validity

- Supporting-fact coverage is not semantic sufficiency. A state can contain every annotated sentence and still be awkward to answer, or can be answerable from a partial chain the annotators did not mark.
- The corpus is a 100-question HotpotQA distractor sample with a closed per-question BM25 index. Results do not transfer automatically to open Wikipedia retrieval.
- The official test split has 20 questions. Steps from the same question are correlated. Bootstrap intervals resample whole questions.
- Oracle NLI sees the gold answer inside the hypothesis. A high oracle score does not mean DeBERTa can judge sufficiency when the answer is unknown.
- Non-oracle NLI takes the best entailment among a few evidence spans. It can assign a high score to a wrong candidate, and it can miss the true answer when that span is not among the four candidates.
- DeBERTa was trained on single-sentence NLI, not multi-hop sufficiency. The hypothesis converter failed on the question ids listed above; those states are excluded from the NLI metrics rather than filled in.
- Qwen's label is not a probability. Invalid outputs are excluded from the SUFFICIENT class but still count as not-stop in the binary view.
- All models see the first 2048 characters of the accumulated evidence, matching the current MiniLM truncation. A supporting sentence past that prefix is invisible to every model while the coverage label still uses the full text. Those states are counted in the config.
- Latency is batch size 1 on the machine recorded below. A batched MiniLM deployment would be faster than the unbatched timing used here for a fair per-state comparison. Production MiniLM cache hits were not used.
- No answer-generation metric is reported. Evidence coverage and answer exact match are different outcomes.

## 10. Recommended Stream A model

Deployment recommendation: `deberta_non_oracle`. Oracle-answer-conditioned DeBERTa is excluded because it uses the gold answer. These models predicted SUFFICIENT on fewer than 15% of truly sufficient test states, so their false-sufficient rate is not a useful win: ['minilm', 'qwen']. `deberta_non_oracle` has test false-sufficient rate 0.148, SUFFICIENT F1 0.356, mean latency 603.403 ms, and peak RSS 1184.547 MB. The priority order is false-sufficient rate, then SUFFICIENT F1, then latency. Overall accuracy alone is not the selection rule.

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
