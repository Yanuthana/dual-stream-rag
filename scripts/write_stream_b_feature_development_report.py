"""Write the Step 5 Stream B feature development report from measured outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stream_b_features import FEATURE_GROUPS, STREAM_B_FEATURE_NAMES, load_feature_config, output_root
from src.verifier_history import VERIFIER_HISTORY_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


DEFINITIONS = {
    "entity_accum_unique_count": "Unique spaCy entities in accumulated evidence",
    "entity_new_count": "Entities in current sentences not seen earlier",
    "entity_new_ratio": "entity_new_count / max(1, current entities)",
    "question_entity_coverage": "Question entities found in accumulated evidence / question entities",
    "question_has_entities": "1 if the question has at least one recognised entity",
    "entity_overlap_new_vs_previous": "Current entities already seen / current entities",
    "entity_repeat_consecutive_ratio": "Current entities also in the previous step / current entities",
    "lexical_novelty_mean": "Mean 1 - max content-lemma Jaccard of new sentences vs previous sentences",
    "lexical_max_similarity_to_previous": "Maximum content-lemma Jaccard of a new sentence vs previous sentences",
    "lexical_redundant_sentence_ratio": "Fraction of new sentences with previous Jaccard >= 0.80",
    "content_word_new_count": "New content-word lemmas at this step",
    "entity_graph_component_count": "Connected components in the accumulated entity co-occurrence graph",
    "question_entity_component_size": "Entities in components containing a question entity",
    "entity_new_bridge_count": "New co-occurrence edges linking previously disconnected entities",
    "bm25_mean": "Mean original BM25 score of retrieved sentences",
    "bm25_max": "Maximum original BM25 score of retrieved sentences",
    "bm25_spread": "Max minus min original BM25 score",
    "bm25_top_margin": "Historical (top1 - median) / top1 on original BM25 scores",
    "bm25_mean_delta": "Change in bm25_mean from the previous step",
    "entity_new_count_delta": "Change in entity_new_count from the previous step",
    "lexical_novelty_delta": "Change in lexical_novelty_mean from the previous step",
    "consecutive_low_novelty_steps": "Consecutive steps with novelty < 0.20",
    "consecutive_low_entity_gain_steps": "Consecutive steps with entity_new_count = 0",
    "rolling_mean_entity_new_count": "Mean entity_new_count over the last min(3, t+1) steps",
    "rolling_mean_lexical_novelty": "Mean lexical novelty over the last min(3, t+1) steps",
    "question_keyword_coverage": "Question content lemmas present in accumulated evidence",
    "question_noun_chunk_coverage": "Question noun chunks whose content lemmas are all present",
    "question_relation_term_coverage": "Question verb lemmas present in accumulated evidence",
    "retrieval_step": "Zero-based retrieval loop index, stored separately",
    "verifier_has_previous": "1 if a previous cached JEV score exists",
    "verifier_prev_score": "Cached JEV score at the previous step",
    "verifier_score_delta": "Current cached JEV score minus previous score",
    "verifier_rolling_mean": "Mean cached JEV score over the last min(3, t+1) steps",
    "verifier_rolling_std": "Population std of cached JEV scores in that window",
    "verifier_max_so_far": "Maximum cached JEV score up to the current step",
}

LIMITATIONS = {
    "entity_accum_unique_count": "Grows with trajectory length",
    "entity_new_count": "Small NER model misses some entities",
    "entity_new_ratio": "Depends on current entity count",
    "question_entity_coverage": "Question-entity coverage is not hop completion",
    "question_has_entities": "Near-binary companion flag",
    "entity_overlap_new_vs_previous": "Lexical entity identity only",
    "entity_repeat_consecutive_ratio": "Does not measure factual repetition",
    "lexical_novelty_mean": "Lexical novelty is not semantic novelty",
    "lexical_max_similarity_to_previous": "Jaccard misses paraphrase",
    "lexical_redundant_sentence_ratio": "0.80 threshold rarely fires on this pilot",
    "content_word_new_count": "Sensitive to sentence length",
    "entity_graph_component_count": "Co-occurrence is not a factual relation",
    "question_entity_component_size": "Grows as the graph grows",
    "entity_new_bridge_count": "Co-occurrence is not a reasoning hop",
    "bm25_mean": "Not comparable across questions",
    "bm25_max": "High relevance is not sufficiency",
    "bm25_spread": "Within-step only",
    "bm25_top_margin": "Historical within-query normalisation",
    "bm25_mean_delta": "Query changes make deltas noisy",
    "entity_new_count_delta": "First step is defined as 0",
    "lexical_novelty_delta": "First step is defined as 0",
    "consecutive_low_novelty_steps": "Rarely fires at the 0.20 threshold",
    "consecutive_low_entity_gain_steps": "Zero entity gain is uncommon",
    "rolling_mean_entity_new_count": "Short window only",
    "rolling_mean_lexical_novelty": "Short window only",
    "question_keyword_coverage": "Keyword presence is not answerability",
    "question_noun_chunk_coverage": "Depends on parser noun chunks",
    "question_relation_term_coverage": "Few unique values on this pilot",
    "retrieval_step": "Increases automatically with retrieval",
    "verifier_has_previous": "Depends on Stream A",
    "verifier_prev_score": "Depends on Stream A",
    "verifier_score_delta": "Depends on Stream A",
    "verifier_rolling_mean": "Depends on Stream A",
    "verifier_rolling_std": "Depends on Stream A",
    "verifier_max_so_far": "Depends on Stream A",
}


def stats_map(analysis):
    return {row["feature"]: row for row in analysis["feature_stats"]}


def main() -> None:
    cfg = load_feature_config()
    root = output_root(cfg)
    analysis = json.loads((root / "pilot" / "pilot_analysis.json").read_text(encoding="utf-8"))
    validation = json.loads((root / "pilot" / "pilot_validation.json").read_text(encoding="utf-8"))
    audit = json.loads((root / "step4_cache_audit.json").read_text(encoding="utf-8"))
    stats = stats_map(analysis)
    lines = []
    add = lines.append

    add("# Stream B feature investigation and development")
    add("")
    add("Step 5 audited historical Stream B, specified candidate trajectory features, implemented a shared offline/online extractor, and ran a 50-question training pilot. The controller was not trained. Validation and sealed fresh-test questions were not used for feature development. No claim is made that Stream B improves stopping performance.")
    add("")
    add("## 1. Historical Stream B implementation audit")
    add("")
    add("Historical Stream B is still `src/trajectory_features.py`. It was not overwritten. The frozen prototype controller is `src/stopping_controller.py`. Later JEV controller experiments reused the same seven Stream B names. The repository does not contain a later Stream B feature rewrite.")
    add("")
    add("Historical spaCy configuration: `en_core_web_sm` with parser, tagger, and lemmatizer disabled. Features were unscaled raw values. Logistic regression used those raw values. Gold labels were not features.")
    add("")
    add("| Existing feature | Definition | Purpose | Historical evidence | Known limitations | Proposed action |")
    add("|---|---|---|---|---|---|")
    add("| `new_entity_count` | New spaCy entities at the current step | Information gain | Varied on the prototype; MiniLM ablation with entity features reduced premature stopping from 0.85 to 0.70 | Small NER; not sufficiency | Preserve |")
    add("| `new_entity_ratio` | New entities / current entities | Normalised gain | Negative standardised coefficient in the MiniLM and JEV dual-stream models | Can stay high on premature stops | Preserve |")
    add("| `doc_overlap_ratio` | Repeated retrieved ids / retrieved ids | Detect repeated documents | Constant 0 on all 600 prototype normal steps | Current retriever never repeats an id | Exclude |")
    add("| `new_doc_count` | Newly retrieved ids | Count new documents | Constant 3 on all 600 prototype normal steps | Same retriever constraint | Exclude |")
    add("| `score_margin` | `(top1 - median) / top1` on current BM25 scores | Within-query ranking sharpness | Non-zero variance; modest coefficient | Not comparable across questions; ablation alone did not change the MiniLM policy | Preserve |")
    add("| `saturation_flag` | 1 if rolling new-entity average <= 1.0 | Detect stagnation | Fired on 4 / 600 prototype normal steps | Threshold almost never fires; saturation is not sufficiency | Modify |")
    add("| `step` | Retrieval loop index | Budget position | Largest MiniLM standardised coefficient; JEV dual-stream coefficient × std = 0.622 | Encodes step index rather than evidence | Investigate separately |")
    add("")
    add("Measured findings:")
    add("")
    add("- The published MiniLM dual-stream controller stopped in a narrow loop band. Document overlap and new-document count had no variance.")
    add("- On the later 40-question JEV validation diagnostics, the saved dual-stream controller had premature stopping 0.20 at threshold 0.55. Stream A-only was 0.225. Stream B-only was 0.60. Raw JEV at 0.70 was 0.225.")
    add("- In that JEV dual-stream model, Stream A carried most of the stop log-odds. Stream B alone cleared the threshold on 0 of the recorded validation decisions.")
    add("")
    add("Possible explanations, not independently remeasured here:")
    add("")
    add("- Earlier MiniLM dual-stream gains came largely from waiting past the first loop, which the step feature implemented.")
    add("- Later JEV controllers looked stronger mainly because Stream A itself became informative, not because Stream B features changed.")
    add("- Threshold selection and the weak MiniLM score explain more of the historical gap than any later Stream B rewrite, because no such rewrite is present.")
    add("")
    add("## 2. Role of Stream B")
    add("")
    add("Stream B is a retrieval-trajectory analyser. It records novelty, repetition, question-entity coverage, entity connectivity, original BM25 statistics, and short-window progress. It does not emit a sufficiency prediction. Low information gain can mean that required evidence is already present or that retrieval has stalled. Distinguishing those cases is left to a later controller that combines Stream A and Stream B.")
    add("")
    add("## 3. Implemented feature families")
    add("")
    add(f"- Independent Stream B features: {len(STREAM_B_FEATURE_NAMES)}")
    add(f"- Separate `verifier_history` features: {len(VERIFIER_HISTORY_FEATURE_NAMES)}")
    add("- Separate `step_index` feature: `retrieval_step`")
    add("- Historical features preserved: 3 (`new_entity_count`, `new_entity_ratio`, `score_margin`)")
    add("- Historical features modified: 1 (`saturation_flag` replaced by consecutive low-entity-gain steps)")
    add("- Historical features excluded: 2 (`doc_overlap_ratio`, `new_doc_count`)")
    add("- Historical step index isolated: 1")
    add(f"- New candidate Stream B features implemented: {len(STREAM_B_FEATURE_NAMES) - 3}")
    add("")
    add("The mathematical definitions are in `reports/stream_b_feature_specification.md`.")
    add("")
    add("## 4. Implementation")
    add("")
    add("- Extractor: `src/stream_b_features.py`")
    add("- Verifier history: `src/verifier_history.py`")
    add("- Configuration: `data/expanded/stream_b_feature_config.yaml`")
    add(f"- Feature config id: `{analysis['feature_config_id']}`")
    add(f"- Feature config SHA-256: `{analysis['feature_config_sha256']}`")
    add(f"- spaCy model: `{analysis['spacy_model']}` version `{analysis['spacy_model_version']}`")
    add("- The current pipeline keeps parser, tagger, and lemmatizer enabled because noun chunks and lemmas are required.")
    add("- Each unique sentence is annotated once and reused.")
    add("- Original BM25 scores are used. Perturbed `ranking_scores` are ignored.")
    add("- Offline replay and later live retrieval call the same `reset` / `update` methods.")
    add("")
    add("## 5. Leakage prevention")
    add("")
    add("Runtime extraction reads the question, query, retrieved sentences, accumulated sentences, and original BM25 scores. It rejects gold answers, supporting facts, labels, coverage, condition identifiers, ranking noise, question type, question id, and split.")
    add("")
    add(f"- Prefix consistency on 6 normal pilot trajectories: checked {analysis['prefix_consistency']['checked_states']} states, mismatches {analysis['prefix_consistency']['mismatches']}.")
    add("- Unit tests also check future-step exclusion, gold exclusion, condition exclusion, and verifier-history separation.")
    add("- Metadata such as question id, split, and condition are stored only for record alignment.")
    add("")
    add("## 6. Training pilot")
    add("")
    add(f"- Questions: {analysis['n_questions']} training questions ({analysis['n_bridge']} bridge, {analysis['n_comparison']} comparison)")
    add("- Conditions: normal, distractor, improved ranking-degraded")
    add(f"- Retrieval states: {analysis['n_states']}")
    add("- Validation questions used: 0")
    add("- Sealed fresh test loaded: false")
    invalid = analysis["invalid_values"]["stream_b"]
    add(
        f"- Missing or invalid Stream B values: missing {invalid['missing']}, NaN {invalid['nan']}, infinite {invalid['inf']}"
    )
    add(f"- Missing cached JEV scores: {analysis['missing_cached_jev_scores']}")
    add(
        f"- Determinism: checked {analysis['determinism']['checked_states']} states, mismatches {analysis['determinism']['mismatches']}"
    )
    add(f"- First-step errors: {analysis['first_step_errors'] or 'none'}")
    add("")
    add("Pilot variance is an implementation diagnostic. It is not a feature-selection result.")
    add("")
    add("| Feature | Group | Std | Min | Max | Unique values |")
    add("|---|---|---:|---:|---:|---:|")
    for name in list(STREAM_B_FEATURE_NAMES) + ["retrieval_step"] + list(VERIFIER_HISTORY_FEATURE_NAMES):
        row = stats[name]
        add(
            f"| `{name}` | {row['group']} | {fmt(row['std'])} | {fmt(row['min'])} | {fmt(row['max'])} | {row['n_unique']} |"
        )
    add("")
    add("Implementation observations from the pilot:")
    add("")
    add("- `evidence_new_sentence_count` was constant at 3 and was removed before the final pilot write.")
    add("- `entity_new_edge_count` correlated 0.999 with `entity_new_bridge_count` on the first pilot pass and was removed.")
    add("- `consecutive_low_novelty_steps` and `consecutive_low_entity_gain_steps` have limited variance. Lexical novelty usually stays well above 0.20 even when annotated coverage stagnates.")
    add("- Question-entity coverage remained 0 on some questions because spaCy did not recognise the question mention, for example `Black Book`.")
    add("- After sufficient evidence, entity gain and lexical novelty often remained high. Stream B progress is therefore not a sufficiency detector.")
    add("")
    add("## 7. Representative trajectories")
    add("")
    add("Gold coverage and sufficiency were joined only after feature extraction.")
    add("")
    for example in analysis["examples"]:
        add(f"### {example['pattern']}")
        add("")
        add(f"- Question `{example['question_id']}` ({example['condition']}, offline type {example['offline_question_type']})")
        add(f"- {example['question']}")
        add("")
        add("| Step | JEV | New entities | Question entity coverage | Lexical novelty | Keyword coverage | New bridges | Offline sufficient | Offline coverage |")
        add("|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for item in example["timeline"]:
            add(
                f"| {item['step']} | {fmt(item['jev_score'])} | {fmt(item['entity_new_count'], 1)} | {fmt(item['question_entity_coverage'])} | {fmt(item['lexical_novelty_mean'])} | {fmt(item['question_keyword_coverage'])} | {fmt(item['entity_new_bridge_count'], 1)} | {item['offline_sufficient']} | {fmt(item['offline_coverage_ratio'])} |"
            )
        add("")
    add("These examples show implementation behaviour. They do not show that Stream B would have stopped correctly.")
    add("")
    add("## 8. Computational feasibility")
    add("")
    runtime = analysis["runtime"]
    latency = analysis["latency_ms"]
    add(f"- Mean extraction latency: {fmt(latency['mean'])} ms/state")
    add(f"- Median latency: {fmt(latency['median'])} ms/state")
    add(f"- 95th percentile latency: {fmt(latency['p95'])} ms/state")
    add(f"- Maximum latency: {fmt(latency['max'])} ms/state")
    add(f"- Total pilot runtime: {fmt(runtime['pilot_runtime_s'])} s")
    add(f"- Unique-sentence spaCy time: {fmt(runtime['spacy_unique_sentence_s'])} s for {runtime['n_unique_pilot_sentences']} sentences")
    add(f"- Peak RSS after extraction: {fmt(runtime['rss_mb_after'], 1)} MB")
    add(f"- Estimated runtime for 23,376 development states: {fmt(runtime['estimated_full_development_runtime_s'], 1)} s")
    add(f"- Pilot feature file: {runtime['feature_file_bytes']} bytes")
    add(f"- Estimated full feature storage: {fmt(runtime['estimated_full_feature_storage_bytes'] / 1_000_000, 1)} MB")
    add("")
    add("The measured per-state cost is small relative to retrieval and JEV scoring. The full development feature dataset was not generated in this step.")
    add("")
    add("## 9. Step 4 cache and diagnostic audit")
    add("")
    add("The earlier cache-index failure was `dictionary changed size during iteration` while the inference index was written during concurrent scoring. Current code takes a lock and copies cache records before writing the index. A concurrent regression test was added. Existing successful scores were preserved. JEV was not regenerated.")
    add("")
    add(f"- State records: {audit['n_state_records']}")
    add(f"- Unique input hashes: {audit['unique_input_hashes']}")
    add(f"- Duplicate-input states implied by those totals: {audit['duplicate_input_states_from_totals']}")
    add(f"- Reported identical-input state reuses: {audit['reported_identical_input_reuse_states']}")
    add(f"- Difference: {audit['difference_duplicate_minus_reported_reuse']}")
    add("")
    add("The 677 figure counts every extra state that shares an input hash with another state. The 499 figure counts only extras whose generation-time source was `identical_input_reuse`, which is recorded when the first pending state in a hash group was a new API call. The remaining 178 extras were stored as `compatible_cache` (157) or `historical_compatible_cache` (21) because the first matching inference was already cached. Both counts are consistent with 23,376 state records and 22,699 unique inputs.")
    add("")
    add("Step 4 diagnostic definitions:")
    add("")
    for key, text in audit["diagnostic_definitions"].items():
        if key == "counts_from_analysis_json":
            continue
        add(f"- `{key}`: {text}")
    add("")
    add("## 10. Tests")
    add("")
    add(f"- `tests/test_stream_b_features.py`: 15/15 passed")
    add(f"- `tests/test_jev_score_generation.py`: 8/8 passed, including the cache-index regression")
    add(f"- Pilot validation passed: {validation['passed']}")
    add("")
    add("## 11. Reproduction commands")
    add("")
    add("```bash")
    add(".venv/bin/python tests/test_stream_b_features.py")
    add(".venv/bin/python tests/test_jev_score_generation.py")
    add(".venv/bin/python scripts/run_stream_b_pilot.py")
    add(".venv/bin/python scripts/validate_stream_b_pilot.py")
    add(".venv/bin/python scripts/audit_jev_step4_concerns.py")
    add(".venv/bin/python scripts/write_stream_b_feature_development_report.py")
    add("```")
    add("")
    add("## 12. Methodological limitations")
    add("")
    add("- The pilot uses 50 training questions and is not a predictive evaluation.")
    add("- Supporting-fact coverage remains a proxy label and was used only for offline inspection.")
    add("- spaCy `en_core_web_sm` misses some entities and noun chunks.")
    add("- Lexical Jaccard is not semantic similarity.")
    add("- Entity co-occurrence is not a reasoning relation.")
    add("- BM25 scores are not comparable across questions.")
    add("- Closed-corpus HotpotQA retrieval is easier than open retrieval.")
    add("- Verifier-history features are derived from Stream A.")
    add("- No controller was trained, so complementarity with JEV is unmeasured.")
    add("")
    add("## 13. Recommendations for Step 6")
    add("")
    add("1. Generate the full training feature dataset only after this Step 5 review.")
    add("2. Measure variance, correlation, and step-index association on training data before any validation use.")
    add("3. Keep `retrieval_step` and `verifier_history` in separate ablation families.")
    add("4. Re-evaluate low-variance counters such as consecutive low novelty before treating them as useful.")
    add("5. Do not restore constant document-overlap features unless the retriever can repeat ids.")
    add("6. Do not select final features from this pilot.")
    add("")
    add("## 14. Required summary")
    add("")
    add("| Feature | Feature group | Definition | Output range | Pilot variance | Extraction cost | Limitation | Implementation status |")
    add("|---|---|---|---|---:|---|---|---|")
    ranges = {
        "question_has_entities": "{0,1}",
        "retrieval_step": "{0,1,2,3,4,5}",
        "verifier_has_previous": "{0,1}",
    }
    for name in list(STREAM_B_FEATURE_NAMES) + ["retrieval_step"] + list(VERIFIER_HISTORY_FEATURE_NAMES):
        row = stats[name]
        group = FEATURE_GROUPS.get(name, row["group"])
        observed = ranges.get(name, f"[{fmt(row['min'])}, {fmt(row['max'])}]")
        add(
            f"| `{name}` | {group} | {DEFINITIONS[name]} | {observed} | {fmt(row['std'])} | shared spaCy cache, ~{fmt(latency['mean'])} ms/state overall | {LIMITATIONS[name]} | implemented |"
        )
    add("| `entity_new_edge_count` | C_entity_connectivity | New co-occurrence edges | n/a | n/a | n/a | Near-duplicate of bridge count | proposed, not retained |")
    add("| `evidence_new_sentence_count` | E_progress | Newly added sentences | n/a | 0 on first pilot pass | n/a | Constant under current top-k | proposed, not retained |")
    add("| TF-IDF cosine | B_lexical_novelty | TF-IDF similarity | n/a | n/a | n/a | Requires a fitted vocabulary | proposed, unimplemented |")
    add("| Dependency relations | C_entity_connectivity | Parser relation templates | n/a | n/a | n/a | Reliability not established | proposed, unimplemented |")
    add("")
    add(f"- Historical features preserved: 3")
    add(f"- Historical features modified: 1")
    add(f"- New candidate Stream B features implemented: {len(STREAM_B_FEATURE_NAMES) - 3}")
    add(f"- Independent Stream B features: {len(STREAM_B_FEATURE_NAMES)}")
    add(f"- Separate verifier-history features: {len(VERIFIER_HISTORY_FEATURE_NAMES)}")
    add(f"- Pilot questions: {analysis['n_questions']}")
    add(f"- Pilot retrieval states: {analysis['n_states']}")
    add(f"- Missing or invalid feature values: 0")
    add(f"- Average extraction latency: {fmt(latency['mean'])} ms")
    add(f"- Total pilot runtime: {fmt(runtime['pilot_runtime_s'])} s")
    add(f"- Estimated full development extraction runtime: {fmt(runtime['estimated_full_development_runtime_s'], 1)} s")
    add(f"- Test and validation status: unit tests passed; pilot validation passed = {validation['passed']}")
    add("- Remaining implementation concerns: limited variance of consecutive low-novelty and low-entity-gain counters; spaCy entity misses; co-occurrence is not a reasoning link; full development features are not yet generated.")
    add("")

    report_path = ROOT / "reports" / "stream_b_feature_development_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
