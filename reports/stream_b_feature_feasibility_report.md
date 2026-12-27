# Step 6 — Stream B Feature Generation and Feasibility Experiments

## 1. Experiment objectives

This step asks whether lightweight retrieval-progress features provide useful information beyond JEV evidence-sufficiency scores, especially for incomplete multi-hop evidence and premature stopping under changing retrieval conditions.

The work generates candidate Stream B features, measures their feasibility, and recommends a compact set for later controller training. It does not train the final controller, retune JEV thresholds, or evaluate the sealed fresh test set.

## 2. Available datasets and split sizes

| Split | Questions | Role in Step 6 |
|---|---:|---|
| Training | 1000 | Feature generation, distribution analysis, diagnostic model fitting |
| Validation | 300 | Diagnostic evaluation only |
| Fresh test | 500 | Sealed and unused |

Development trajectories processed: 3900 question-condition trajectories and 23376 retrieval states.
Retrieval conditions implemented in the repository and used here: `normal`, `distractor`, and `ranking_degraded`.
Trajectory generation elapsed time: 266.4 seconds. The sealed fresh-test file was not opened.
JEV scoring mode: full. Failed states: 0.

## 3. Inspection findings that constrained the experiments

- The expanded 1000/300/500 splits were already prepared, but expanded trajectories and JEV caches were missing at the start of Step 6. They were generated for train and validation only.
- BM25 retrieval is closed-corpus and sentence-level. Already retrieved sentence IDs are excluded from later steps, so sentence-ID overlap is structurally zero.
- Follow-up queries are entity-augmented, so raw BM25 scores are not directly comparable across steps. Relative and within-step features were therefore included.
- Previous prototype Stream B used new-entity count/ratio, document overlap, score margin, and a saturation flag. Document overlap was constant in the earlier cache because of the same exclusion rule.
- Previous JEV dual-stream diagnostics on the 40-question prototype validation split were the most promising controller results, but they are not reused as Step 6 scores.

## 4. Feature definitions

All features at step *t* use only the question, retrieved sentences through step *t*, accumulated evidence through step *t*, original BM25 scores of completed steps, extracted entities from already retrieved text, and the current step index.

| Feature | Group | Definition |
|---|---|---|
| `retrieval_step` | F_step_volume | Zero-based retrieval loop index. |
| `n_unique_sentences` | F_step_volume | Number of unique accumulated sentence IDs. |
| `n_new_sentences` | F_step_volume | Number of sentence IDs first seen at the current step. |
| `n_unique_titles` | F_step_volume | Number of unique document titles in accumulated evidence. |
| `n_new_titles` | F_step_volume | Number of titles first seen at the current step. |
| `accum_evidence_chars` | F_step_volume | Character length of accumulated evidence. |
| `accum_evidence_chars_delta` | F_step_volume | Change in accumulated character length from the previous step. |
| `remaining_unseen_sentences` | F_step_volume | Unseen sentences remaining in the current question corpus. |
| `query_changed` | F_step_volume | 1 if the current query differs from the previous query. |
| `entity_new_count` | A_entity | Named entities in the current step that were not seen earlier. |
| `entity_accum_unique_count` | A_entity | Unique named entities in accumulated evidence. |
| `entity_new_ratio` | A_entity | entity_new_count / max(1, entities in the current step). |
| `entity_overlap_consecutive` | A_entity | Jaccard overlap between current-step and previous-step entities. |
| `entity_repeat_ratio` | A_entity | Fraction of current-step entities already seen in earlier evidence. |
| `question_entity_coverage` | A_entity | Fraction of question entities present in accumulated evidence. |
| `question_has_entities` | A_entity | 1 if spaCy found at least one question entity. |
| `unresolved_question_entity_count` | A_entity | Question entities still absent from accumulated evidence. |
| `unresolved_question_entity_ratio` | A_entity | Unresolved question entities / question entities. |
| `tfidf_novelty_mean` | B_semantic_novelty | 1 minus mean max TF-IDF cosine similarity of new sentences to previous evidence. |
| `tfidf_max_similarity_to_previous` | B_semantic_novelty | Mean max TF-IDF cosine similarity of new sentences to previous evidence. |
| `tfidf_question_evidence_similarity` | B_semantic_novelty | TF-IDF cosine similarity between the question and accumulated evidence. |
| `tfidf_question_evidence_delta` | B_semantic_novelty | Change in question-evidence TF-IDF similarity from the previous step. |
| `lexical_jaccard_novelty` | B_semantic_novelty | Mean Jaccard novelty of current sentences against previous sentences. |
| `content_word_new_count` | B_semantic_novelty | New content-word lemmas introduced at the current step. |
| `content_word_new_ratio` | B_semantic_novelty | New content words / current-step content words. |
| `question_keyword_coverage` | B_semantic_novelty | Fraction of question content words present in accumulated evidence. |
| `sentence_overlap_consecutive` | C_redundancy | Jaccard overlap of current and previous retrieved sentence IDs. |
| `previously_seen_sentence_ratio` | C_redundancy | Fraction of current sentence IDs retrieved in an earlier step. |
| `title_overlap_consecutive` | C_redundancy | Jaccard overlap of current and previous retrieved titles. |
| `previously_seen_title_ratio` | C_redundancy | Fraction of current titles already seen in earlier evidence. |
| `repeated_content_word_ratio` | C_redundancy | Fraction of current content words already seen earlier. |
| `lexical_redundant_sentence_ratio` | C_redundancy | Fraction of current sentences with Jaccard similarity ≥ 0.80 to a previous sentence. |
| `consecutive_low_novelty_steps` | C_redundancy | Consecutive steps with TF-IDF novelty below 0.20. |
| `novelty_trend` | C_redundancy | Current TF-IDF novelty minus previous-step TF-IDF novelty. |
| `rolling_mean_tfidf_novelty` | C_redundancy | Mean TF-IDF novelty over the last three observed steps. |
| `bm25_max` | D_bm25 | Maximum original BM25 score among sentences retrieved at the current step. |
| `bm25_mean` | D_bm25 | Mean original BM25 score at the current step. |
| `bm25_spread` | D_bm25 | Max minus min original BM25 score at the current step. |
| `bm25_top_margin` | D_bm25 | Within-step (top-1 − median) / top-1 using original BM25 scores. |
| `bm25_within_step_cv` | D_bm25 | Coefficient of variation of current-step original BM25 scores. |
| `bm25_max_delta` | D_bm25 | Current max BM25 minus previous-step max BM25. |
| `bm25_mean_delta` | D_bm25 | Current mean BM25 minus previous-step mean BM25. |
| `bm25_max_ratio_to_first` | D_bm25 | Current max BM25 / first-step max BM25. |
| `bm25_mean_ratio_to_first` | D_bm25 | Current mean BM25 / first-step mean BM25. |
| `bm25_max_trend` | D_bm25 | Least-squares slope of observed max BM25 scores. |
| `entity_bridge_count` | E_multihop | Current-step entities that already appeared in earlier evidence. This is co-occurrence, not a verified relation. |
| `sentence_bridge_count` | E_multihop | New sentences that mention both a previously seen entity and a new entity. |
| `cross_document_entity_ratio` | E_multihop | Fraction of accumulated entities that appear in more than one document title. |
| `question_entity_component_size` | E_multihop | Size of the entity-graph component containing question entities. |
| `entity_graph_component_count` | E_multihop | Connected components in the sentence-level entity co-occurrence graph. |
| `question_entities_in_new_count` | E_multihop | Question entities mentioned in the current retrieved sentences. |
| `title_diversity` | E_multihop | Unique accumulated titles / unique accumulated sentences. |
| `new_title_entity_link_count` | E_multihop | New titles whose entities overlap previously seen entities. |
| `prototype_new_entity_count` | existing_stream_b | Prototype Stream B new-entity count. |
| `prototype_new_entity_ratio` | existing_stream_b | Prototype Stream B new-entity ratio. |
| `prototype_doc_overlap_ratio` | existing_stream_b | Prototype Stream B document/sentence overlap. |
| `prototype_new_doc_count` | existing_stream_b | Prototype Stream B new-document count. |
| `prototype_score_margin` | existing_stream_b | Prototype Stream B BM25 score margin. |
| `prototype_saturation_flag` | existing_stream_b | Prototype saturation flag from the previous two entity-gain values. |

Entity co-occurrence is not treated as verified evidence connectivity. `sentence_bridge_count` and `cross_document_entity_ratio` are lightweight proxies for links across retrieved passages. Gold supporting facts were used only to build STOP/CONTINUE labels for analysis.

## 5. Experimental methodology

Feature records were generated for every train and validation question under all three retrieval conditions. Diagnostic logistic models were fitted on training questions only and evaluated on validation questions only. Step-level observations from the same question were not treated as independent when uncertainty intervals were required; Experiment 3 used question-level bootstrap resampling.

The high-JEV diagnostic cutoff remained the previously frozen value 0.70. No STOP threshold was tuned for a final controller. Offline trajectory replay was used only as a diagnostic of sequential stopping behaviour.

## 6. Results

### Experiment 1 — Distribution and variance

Constant training features: `sentence_overlap_consecutive`, `previously_seen_sentence_ratio`, `prototype_doc_overlap_ratio`.
Near-constant training features: `query_changed`, `question_has_entities`, `sentence_overlap_consecutive`, `previously_seen_sentence_ratio`, `consecutive_low_novelty_steps`, `prototype_doc_overlap_ratio`, `prototype_saturation_flag`.
Highly sparse training features (≥90% zeros): `sentence_overlap_consecutive`, `previously_seen_sentence_ratio`, `lexical_redundant_sentence_ratio`, `consecutive_low_novelty_steps`, `prototype_doc_overlap_ratio`, `prototype_saturation_flag`.

Sentence-overlap features are expected to be constant because the retriever excludes already retrieved sentence IDs. That is a property of the retrieval pipeline, not a coding error.

### Experiment 2 — Correlation and redundancy

Feature pairs with |Pearson| or |Spearman| ≥ 0.90 on the training split: 20.

| Feature A | Feature B | Pearson | Spearman |
|---|---|---:|---:|
| `n_new_sentences` | `prototype_new_doc_count` | 1.0000 | 1.0000 |
| `entity_new_count` | `prototype_new_entity_count` | 1.0000 | 1.0000 |
| `entity_new_ratio` | `prototype_new_entity_ratio` | 1.0000 | 1.0000 |
| `content_word_new_ratio` | `repeated_content_word_ratio` | -1.0000 | -1.0000 |
| `bm25_top_margin` | `prototype_score_margin` | 1.0000 | 1.0000 |
| `tfidf_novelty_mean` | `tfidf_max_similarity_to_previous` | -1.0000 | -1.0000 |
| `retrieval_step` | `n_unique_sentences` | 1.0000 | 1.0000 |
| `entity_new_ratio` | `entity_repeat_ratio` | -0.9813 | -0.9952 |
| `entity_repeat_ratio` | `prototype_new_entity_ratio` | -0.9813 | -0.9952 |
| `n_new_titles` | `previously_seen_title_ratio` | -0.9535 | -0.9496 |
| `unresolved_question_entity_count` | `unresolved_question_entity_ratio` | 0.7993 | 0.9467 |
| `bm25_max` | `bm25_mean` | 0.9418 | 0.9417 |
| `n_unique_sentences` | `accum_evidence_chars` | 0.9212 | 0.9372 |
| `retrieval_step` | `accum_evidence_chars` | 0.9211 | 0.9371 |
| `entity_repeat_ratio` | `entity_bridge_count` | 0.8161 | 0.9155 |
| `tfidf_novelty_mean` | `lexical_jaccard_novelty` | 0.9092 | 0.9141 |
| `tfidf_max_similarity_to_previous` | `lexical_jaccard_novelty` | -0.9092 | -0.9141 |
| `accum_evidence_chars` | `entity_accum_unique_count` | 0.8936 | 0.9108 |
| `entity_new_ratio` | `entity_bridge_count` | -0.7998 | -0.9107 |
| `entity_bridge_count` | `prototype_new_entity_ratio` | -0.7998 | -0.9107 |

### Experiment 3 — Sufficient versus insufficient states

| Feature | Mean sufficient | Mean insufficient | Difference | Bootstrap 95% CI |
|---|---:|---:|---:|---|
| `accum_evidence_chars` | 1755.9195 | 1196.9121 | 559.0074 | [527.8170, 595.7953] |
| `entity_accum_unique_count` | 39.9480 | 27.7828 | 12.1651 | [11.2606, 13.1538] |
| `accum_evidence_chars_delta` | 428.6633 | 418.9363 | 9.7271 | [3.7434, 16.0470] |
| `question_entity_component_size` | 23.5736 | 15.3872 | 8.1863 | [6.9858, 9.3851] |
| `remaining_unseen_sentences` | 54.6802 | 62.2255 | -7.5453 | [-8.8442, -6.0584] |
| `n_unique_sentences` | 12.3389 | 8.6112 | 3.7277 | [3.5840, 3.9073] |
| `n_unique_titles` | 7.7560 | 5.9445 | 1.8115 | [1.7129, 1.9332] |
| `content_word_new_count` | 21.9806 | 23.7607 | -1.7801 | [-2.2321, -1.3253] |
| `retrieval_step` | 3.1133 | 1.8704 | 1.2429 | [1.1951, 1.3028] |
| `bm25_max` | 9.5295 | 10.6481 | -1.1186 | [-1.4775, -0.8288] |
| `bm25_max_trend` | -1.5050 | -0.4265 | -1.0785 | [-1.3077, -0.8294] |
| `entity_graph_component_count` | 4.8027 | 3.9060 | 0.8967 | [0.7243, 1.0813] |

### Experiment 4 — Premature stopping risk

Training states with JEV ≥ 0.7: 9681. Of these, 2115 had incomplete gold evidence and 7566 were sufficient.
Validation high-JEV states: 2658; validation high-JEV incomplete states: 568.

| Feature | Mean in high-JEV incomplete states | Mean in high-JEV sufficient states | Cohen's d |
|---|---:|---:|---:|
| `jev_score` | 0.8620 | 0.9077 | -0.6357 |
| `entity_accum_unique_count` | 29.3631 | 39.5720 | -0.6037 |
| `retrieval_step` | 2.1409 | 3.0760 | -0.6006 |
| `n_unique_sentences` | 9.4227 | 12.2268 | -0.6003 |
| `accum_evidence_chars` | 1312.1896 | 1744.5427 | -0.5845 |
| `n_unique_titles` | 6.3437 | 7.7246 | -0.5722 |
| `query_changed` | 0.7934 | 0.9422 | -0.5318 |
| `question_keyword_coverage` | 0.8941 | 0.9416 | -0.4719 |
| `title_diversity` | 0.7381 | 0.6712 | 0.4219 |
| `entity_graph_component_count` | 3.6719 | 4.7215 | -0.3920 |
| `previously_seen_title_ratio` | 0.3612 | 0.4934 | -0.3720 |
| `n_new_titles` | 1.7537 | 1.3919 | 0.3589 |

A non-zero effect size is a warning-signal candidate only. It does not by itself show that the feature prevents premature stopping.

### Experiment 5 and Phase 6 — Complementarity and group comparisons

| Model | Validation ROC-AUC | Validation STOP F1 | Premature STOP rate among insufficient states | Insufficient-state CONTINUE recall | Replay premature STOP rate |
|---|---:|---:|---:|---:|---:|
| jev_alone | 0.8603 | 0.7908 | 0.2309 | 0.7691 | 0.2556 |
| jev_plus_step | 0.8755 | 0.8113 | 0.2164 | 0.7836 | 0.2389 |
| jev_plus_existing_stream_b | 0.8629 | 0.7946 | 0.2331 | 0.7669 | 0.2544 |
| jev_plus_entity | 0.8795 | 0.8120 | 0.2134 | 0.7866 | 0.2344 |
| jev_plus_semantic_novelty | 0.8699 | 0.8063 | 0.2230 | 0.7770 | 0.2456 |
| jev_plus_redundancy | 0.8705 | 0.8075 | 0.2227 | 0.7773 | 0.2467 |
| jev_plus_bm25 | 0.8670 | 0.8016 | 0.2201 | 0.7799 | 0.2467 |
| jev_plus_multihop | 0.8749 | 0.8092 | 0.2190 | 0.7810 | 0.2356 |
| jev_plus_step_volume | 0.8786 | 0.8146 | 0.2145 | 0.7855 | 0.2333 |
| jev_plus_compact_entity_titles | 0.8807 | 0.8096 | 0.2164 | 0.7836 | 0.2411 |
| jev_step_plus_compact_entity_titles | 0.8791 | 0.8143 | 0.2138 | 0.7862 | 0.2356 |
| jev_plus_compact_entity_titles_keywords | 0.8805 | 0.8137 | 0.2164 | 0.7836 | 0.2444 |
| jev_step_plus_compact_entity_titles_keywords | 0.8794 | 0.8121 | 0.2175 | 0.7825 | 0.2422 |
| jev_plus_compact_plus_bm25_ratio | 0.8829 | 0.8141 | 0.2152 | 0.7848 | 0.2411 |
| jev_step_plus_compact_plus_bm25_ratio | 0.8816 | 0.8139 | 0.2152 | 0.7848 | 0.2411 |
| jev_plus_compact_plus_question_entities | 0.8830 | 0.8149 | 0.2126 | 0.7874 | 0.2400 |
| jev_step_plus_compact_plus_question_entities | 0.8817 | 0.8147 | 0.2126 | 0.7874 | 0.2400 |

These figures are diagnostic feature experiments, not final live RAG performance. Answer accuracy was not measured because no answer-generation stage is implemented.

Largest validation AUC gains from adding one Stream B feature to JEV + step:

| Feature | Independent AUC | JEV+step+feature AUC | Gain over JEV+step |
|---|---:|---:|---:|
| `entity_accum_unique_count` | 0.7100 | 0.8791 | 0.0036 |
| `bm25_mean_ratio_to_first` | 0.6718 | 0.8787 | 0.0032 |
| `bm25_max_ratio_to_first` | 0.6613 | 0.8776 | 0.0020 |
| `accum_evidence_chars` | 0.7146 | 0.8772 | 0.0017 |
| `bm25_max_trend` | 0.6651 | 0.8772 | 0.0017 |
| `question_entity_component_size` | 0.6590 | 0.8766 | 0.0010 |
| `tfidf_question_evidence_similarity` | 0.5832 | 0.8764 | 0.0009 |
| `entity_new_count` | 0.5179 | 0.8764 | 0.0009 |
| `prototype_new_entity_count` | 0.5179 | 0.8764 | 0.0009 |
| `query_changed` | 0.6109 | 0.8764 | 0.0009 |

### Experiment 6 — Retrieval-condition robustness

Condition-specific Cohen's d for selected features, using the combined development states. Positive values mean the feature is higher in sufficient states.

| Feature | Normal d | Distractor d | Ranking-degraded d |
|---|---:|---:|---:|
| `entity_accum_unique_count` | 0.7206 | 0.6317 | 0.8241 |
| `n_unique_titles` | 0.7516 | 0.6355 | 0.8877 |
| `question_keyword_coverage` | 0.6850 | 0.7989 | 0.7547 |
| `bm25_mean_ratio_to_first` | -0.4584 | -0.4368 | -0.3290 |

Paired validation deltas versus normal retrieval for the same questions are stored in `experiment6_paired_condition_deltas.csv`. Ranking degradation slightly reduced question-entity coverage, while distractor retrieval increased unique titles. Raw BM25 maxima rose under the distractor condition, which is why relative BM25 features were preferred.
Mean paired distractor-minus-normal change in `bm25_max`: 6.5742.
Paired comparisons control for question identity. They do not control for the fact that distractor retrieval uses a larger corpus.

### Experiment 7 — Computational feasibility

Mean per-step extraction time on the timing sample: 12.96 ms; median 11.93 ms; p95 18.07 ms.
MiniLM embedding feasibility timing: 11.36 ms per text after a 90.70 s model load. Embeddings were not added to the candidate set because they were not already cached for the expanded development set.
Feature extraction uses spaCy `en_core_web_sm` and per-step TF-IDF. It does not call JEV or any other LLM. Incremental updates reuse cached linguistic annotations.

## 7. Interpretation

Measured observations are reported above. The interpretation below distinguishes those measurements from hypotheses about later controller behaviour.

Measured diagnostic observations:

- JEV alone reached validation ROC-AUC 0.8603.
- Adding retrieval step raised validation ROC-AUC to 0.8755.
- The historical Stream B features reached validation ROC-AUC 0.8629, close to JEV alone.
- The entity group reached validation ROC-AUC 0.8795.
- The recommended compact Stream B set with JEV reached validation ROC-AUC 0.8829 and validation replay premature-stop rate 0.2411.
- The compact set improved validation ROC-AUC relative to JEV+step, but its offline replay premature-stop rate (0.2411) was not lower than JEV+step (0.2389). AUC gains therefore do not by themselves demonstrate fewer premature stops.

High-JEV incomplete states tended to occur earlier and with fewer accumulated entities, titles, and evidence characters than high-JEV sufficient states. That is a measured warning pattern, not proof that a later controller will eliminate premature stopping.

Hypothesis: a controller that refuses to STOP when accumulated entity and title growth remain low may reduce premature stopping. This remains a hypothesis until the later controller is trained and evaluated on sequential retrieval.

Question-entity coverage and sentence-bridge features distinguished sufficient from insufficient states in descriptive comparisons, but they added little validation AUC beyond JEV and step. spaCy also missed some HotpotQA question entities, which limits those features as live incomplete-evidence detectors.

## 8. Recommended Stream B feature set

Recommended features:

- `entity_accum_unique_count`: Largest single-feature validation AUC gain over JEV+step, strong separation of sufficient and insufficient states, and a clear high-JEV incomplete-evidence warning: false-positive states have fewer accumulated entities.
- `n_unique_titles`: Captures multi-document evidence growth, remains informative across retrieval conditions, and is not equivalent to sentence count because later steps can revisit a title.
- `question_keyword_coverage`: Question-to-evidence lexical coverage stays higher in sufficient states under all three retrieval conditions and is cheaper than another model inference.
- `bm25_mean_ratio_to_first`: Relative BM25 change is more meaningful than raw cross-query score comparison and added complementary diagnostic value beyond JEV and step.

Features excluded from the recommended set are listed in `phase7_feature_selection.json`.

## 9. Limitations

- Labels measure annotated supporting-sentence coverage, not answer correctness.
- Offline replay cannot change later retrieval after a diagnostic STOP.
- spaCy NER misses some HotpotQA entities, especially titles that are not tagged as named entities.
- BM25 scores change when the follow-up query changes.
- Distractor construction uses gold supporting facts only to keep required evidence out of injected passages.
- The sealed 500-question fresh test was not used.
- Diagnostic models are not the final dual-stream controller.

## 10. Implications and next steps

The next stage should train the dual-stream controller on training questions using JEV plus the recommended Stream B features, select any controller threshold on validation questions only, and keep the fresh test sealed until the final evaluation.

## 11. Implementation summary

Files created:

- `data/expanded/stream_b_feasibility_config.yaml`
- `src/stream_b_full_features.py`
- `tests/test_stream_b_full_features.py`
- `scripts/generate_stream_b_full_features.py`
- `scripts/run_stream_b_feasibility.py`
- `scripts/finalize_stream_b_feasibility.py`
- `scripts/write_stream_b_feasibility_report.py`
- `outputs/expanded/trajectories/` development trajectories for train and validation
- `outputs/expanded/jev_scores/` cached JEV scores for train and validation
- `outputs/expanded/stream_b_feasibility/` feature tables, results, and plots
- `reports/stream_b_feature_feasibility_report.md`

Files modified:

- None of the historical prototype, Step 5 Stream B extractor, JEV thresholds, or saved controllers were overwritten.
- `outputs/expanded/trajectories/manifest.json` was written so later preservation checks could hash the newly generated trajectories.

Questions processed: 1000 training and 300 validation. Trajectories processed: 3900. Retrieval states processed: 23376.
Tests completed: 6 new Stream B full-feature tests, 15 existing Step 5 Stream B tests, trajectory validation, JEV score validation, and a 48-state real-trajectory prefix check.
Unavailable or limited experiments: MiniLM embeddings were timed but not added as features because they were not cached for the expanded set. Answer accuracy was not measured. The sealed fresh test was not evaluated.

Measured outputs used in this report:

- `outputs/expanded/stream_b_feasibility/features/`
- `outputs/expanded/stream_b_feasibility/results/`
- `outputs/expanded/stream_b_feasibility/plots/`

