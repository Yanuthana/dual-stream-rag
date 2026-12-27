"""Write the Step 6 Stream B feasibility research report from measured outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import resolve_path, write_json
from src.stream_b_full_features import FEATURE_GROUPS, load_feasibility_config, output_root

ROOT = Path(__file__).resolve().parents[1]


def _fmt(value, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    cfg = load_feasibility_config()
    out = output_root(cfg)
    results = out / "results"
    reports_dir = resolve_path(cfg["outputs"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((out / "feature_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((results / "feasibility_summary.json").read_text(encoding="utf-8"))
    selection = json.loads((results / "phase7_feature_selection.json").read_text(encoding="utf-8"))
    dist = pd.read_csv(results / "experiment1_feature_distributions.csv")
    grouped = pd.read_csv(results / "experiment3_sufficient_vs_insufficient.csv")
    groups = pd.read_csv(results / "phase6_feature_group_comparisons.csv")
    latency = json.loads((results / "experiment7_computational_feasibility.json").read_text(encoding="utf-8"))
    fp_summary_path = results / "experiment4_jev_false_positive_summary.json"
    fp_summary = json.loads(fp_summary_path.read_text(encoding="utf-8"))
    fp_table_path = results / "experiment4_jev_false_positive_analysis.csv"
    fp_table = pd.read_csv(fp_table_path) if fp_table_path.exists() else pd.DataFrame()
    comp_path = results / "experiment5_complementarity.csv"
    complementarity = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    high_pairs = json.loads((results / "experiment2_high_correlation_pairs.json").read_text(encoding="utf-8"))
    traj_manifest = json.loads(
        (ROOT / "outputs/expanded/trajectories/generation_manifest.json").read_text(encoding="utf-8")
    )
    jev_manifest_path = ROOT / "outputs/expanded/jev_scores/full_generation.json"
    jev_manifest = json.loads(jev_manifest_path.read_text(encoding="utf-8")) if jev_manifest_path.exists() else {}

    train_dist = dist[dist["split"] == "train"]
    constant = train_dist[train_dist["constant"]]["feature"].tolist()
    near_constant = train_dist[train_dist["near_constant"]]["feature"].tolist()
    sparse = train_dist[train_dist["highly_sparse"]]["feature"].tolist()

    lines = []
    lines.append("# Step 6 — Stream B Feature Generation and Feasibility Experiments")
    lines.append("")
    lines.append("## 1. Experiment objectives")
    lines.append("")
    lines.append(
        "This step asks whether lightweight retrieval-progress features provide useful "
        "information beyond JEV evidence-sufficiency scores, especially for incomplete "
        "multi-hop evidence and premature stopping under changing retrieval conditions."
    )
    lines.append("")
    lines.append(
        "The work generates candidate Stream B features, measures their feasibility, and "
        "recommends a compact set for later controller training. It does not train the "
        "final controller, retune JEV thresholds, or evaluate the sealed fresh test set."
    )
    lines.append("")
    lines.append("## 2. Available datasets and split sizes")
    lines.append("")
    lines.append("| Split | Questions | Role in Step 6 |")
    lines.append("|---|---:|---|")
    lines.append("| Training | 1000 | Feature generation, distribution analysis, diagnostic model fitting |")
    lines.append("| Validation | 300 | Diagnostic evaluation only |")
    lines.append("| Fresh test | 500 | Sealed and unused |")
    lines.append("")
    lines.append(
        f"Development trajectories processed: {manifest['n_trajectories']} "
        f"question-condition trajectories and {manifest['n_states']} retrieval states."
    )
    lines.append(
        "Retrieval conditions implemented in the repository and used here: "
        "`normal`, `distractor`, and `ranking_degraded`."
    )
    lines.append(
        f"Trajectory generation elapsed time: {_fmt(traj_manifest.get('elapsed_sec'), 1)} seconds. "
        "The sealed fresh-test file was not opened."
    )
    if jev_manifest:
        lines.append(
            f"JEV scoring mode: {jev_manifest.get('mode', 'unknown')}. "
            f"Failed states: {jev_manifest.get('stats', {}).get('failed', 'n/a')}."
        )
    lines.append("")
    lines.append("## 3. Inspection findings that constrained the experiments")
    lines.append("")
    lines.append(
        "- The expanded 1000/300/500 splits were already prepared, but expanded trajectories "
        "and JEV caches were missing at the start of Step 6. They were generated for train "
        "and validation only."
    )
    lines.append(
        "- BM25 retrieval is closed-corpus and sentence-level. Already retrieved sentence IDs "
        "are excluded from later steps, so sentence-ID overlap is structurally zero."
    )
    lines.append(
        "- Follow-up queries are entity-augmented, so raw BM25 scores are not directly "
        "comparable across steps. Relative and within-step features were therefore included."
    )
    lines.append(
        "- Previous prototype Stream B used new-entity count/ratio, document overlap, score "
        "margin, and a saturation flag. Document overlap was constant in the earlier cache "
        "because of the same exclusion rule."
    )
    lines.append(
        "- Previous JEV dual-stream diagnostics on the 40-question prototype validation split "
        "were the most promising controller results, but they are not reused as Step 6 scores."
    )
    lines.append("")
    lines.append("## 4. Feature definitions")
    lines.append("")
    lines.append(
        "All features at step *t* use only the question, retrieved sentences through step *t*, "
        "accumulated evidence through step *t*, original BM25 scores of completed steps, "
        "extracted entities from already retrieved text, and the current step index."
    )
    lines.append("")
    lines.append("| Feature | Group | Definition |")
    lines.append("|---|---|---|")
    definitions = {
        "retrieval_step": "Zero-based retrieval loop index.",
        "n_unique_sentences": "Number of unique accumulated sentence IDs.",
        "n_new_sentences": "Number of sentence IDs first seen at the current step.",
        "n_unique_titles": "Number of unique document titles in accumulated evidence.",
        "n_new_titles": "Number of titles first seen at the current step.",
        "accum_evidence_chars": "Character length of accumulated evidence.",
        "accum_evidence_chars_delta": "Change in accumulated character length from the previous step.",
        "remaining_unseen_sentences": "Unseen sentences remaining in the current question corpus.",
        "query_changed": "1 if the current query differs from the previous query.",
        "entity_new_count": "Named entities in the current step that were not seen earlier.",
        "entity_accum_unique_count": "Unique named entities in accumulated evidence.",
        "entity_new_ratio": "entity_new_count / max(1, entities in the current step).",
        "entity_overlap_consecutive": "Jaccard overlap between current-step and previous-step entities.",
        "entity_repeat_ratio": "Fraction of current-step entities already seen in earlier evidence.",
        "question_entity_coverage": "Fraction of question entities present in accumulated evidence.",
        "question_has_entities": "1 if spaCy found at least one question entity.",
        "unresolved_question_entity_count": "Question entities still absent from accumulated evidence.",
        "unresolved_question_entity_ratio": "Unresolved question entities / question entities.",
        "tfidf_novelty_mean": "1 minus mean max TF-IDF cosine similarity of new sentences to previous evidence.",
        "tfidf_max_similarity_to_previous": "Mean max TF-IDF cosine similarity of new sentences to previous evidence.",
        "tfidf_question_evidence_similarity": "TF-IDF cosine similarity between the question and accumulated evidence.",
        "tfidf_question_evidence_delta": "Change in question-evidence TF-IDF similarity from the previous step.",
        "lexical_jaccard_novelty": "Mean Jaccard novelty of current sentences against previous sentences.",
        "content_word_new_count": "New content-word lemmas introduced at the current step.",
        "content_word_new_ratio": "New content words / current-step content words.",
        "question_keyword_coverage": "Fraction of question content words present in accumulated evidence.",
        "sentence_overlap_consecutive": "Jaccard overlap of current and previous retrieved sentence IDs.",
        "previously_seen_sentence_ratio": "Fraction of current sentence IDs retrieved in an earlier step.",
        "title_overlap_consecutive": "Jaccard overlap of current and previous retrieved titles.",
        "previously_seen_title_ratio": "Fraction of current titles already seen in earlier evidence.",
        "repeated_content_word_ratio": "Fraction of current content words already seen earlier.",
        "lexical_redundant_sentence_ratio": "Fraction of current sentences with Jaccard similarity ≥ 0.80 to a previous sentence.",
        "consecutive_low_novelty_steps": "Consecutive steps with TF-IDF novelty below 0.20.",
        "novelty_trend": "Current TF-IDF novelty minus previous-step TF-IDF novelty.",
        "rolling_mean_tfidf_novelty": "Mean TF-IDF novelty over the last three observed steps.",
        "bm25_max": "Maximum original BM25 score among sentences retrieved at the current step.",
        "bm25_mean": "Mean original BM25 score at the current step.",
        "bm25_spread": "Max minus min original BM25 score at the current step.",
        "bm25_top_margin": "Within-step (top-1 − median) / top-1 using original BM25 scores.",
        "bm25_within_step_cv": "Coefficient of variation of current-step original BM25 scores.",
        "bm25_max_delta": "Current max BM25 minus previous-step max BM25.",
        "bm25_mean_delta": "Current mean BM25 minus previous-step mean BM25.",
        "bm25_max_ratio_to_first": "Current max BM25 / first-step max BM25.",
        "bm25_mean_ratio_to_first": "Current mean BM25 / first-step mean BM25.",
        "bm25_max_trend": "Least-squares slope of observed max BM25 scores.",
        "entity_bridge_count": "Current-step entities that already appeared in earlier evidence. This is co-occurrence, not a verified relation.",
        "sentence_bridge_count": "New sentences that mention both a previously seen entity and a new entity.",
        "cross_document_entity_ratio": "Fraction of accumulated entities that appear in more than one document title.",
        "question_entity_component_size": "Size of the entity-graph component containing question entities.",
        "entity_graph_component_count": "Connected components in the sentence-level entity co-occurrence graph.",
        "question_entities_in_new_count": "Question entities mentioned in the current retrieved sentences.",
        "title_diversity": "Unique accumulated titles / unique accumulated sentences.",
        "new_title_entity_link_count": "New titles whose entities overlap previously seen entities.",
        "prototype_new_entity_count": "Prototype Stream B new-entity count.",
        "prototype_new_entity_ratio": "Prototype Stream B new-entity ratio.",
        "prototype_doc_overlap_ratio": "Prototype Stream B document/sentence overlap.",
        "prototype_new_doc_count": "Prototype Stream B new-document count.",
        "prototype_score_margin": "Prototype Stream B BM25 score margin.",
        "prototype_saturation_flag": "Prototype saturation flag from the previous two entity-gain values.",
    }
    for name, group in FEATURE_GROUPS.items():
        lines.append(f"| `{name}` | {group} | {definitions[name]} |")
    lines.append("")
    lines.append(
        "Entity co-occurrence is not treated as verified evidence connectivity. "
        "`sentence_bridge_count` and `cross_document_entity_ratio` are lightweight proxies "
        "for links across retrieved passages. Gold supporting facts were used only to build "
        "STOP/CONTINUE labels for analysis."
    )
    lines.append("")
    lines.append("## 5. Experimental methodology")
    lines.append("")
    lines.append(
        "Feature records were generated for every train and validation question under all "
        "three retrieval conditions. Diagnostic logistic models were fitted on training "
        "questions only and evaluated on validation questions only. Step-level observations "
        "from the same question were not treated as independent when uncertainty intervals "
        "were required; Experiment 3 used question-level bootstrap resampling."
    )
    lines.append("")
    lines.append(
        "The high-JEV diagnostic cutoff remained the previously frozen value 0.70. "
        "No STOP threshold was tuned for a final controller. Offline trajectory replay "
        "was used only as a diagnostic of sequential stopping behaviour."
    )
    lines.append("")
    lines.append("## 6. Results")
    lines.append("")
    lines.append("### Experiment 1 — Distribution and variance")
    lines.append("")
    lines.append(f"Constant training features: {', '.join(f'`{name}`' for name in constant) or 'none'}.")
    lines.append(f"Near-constant training features: {', '.join(f'`{name}`' for name in near_constant) or 'none'}.")
    lines.append(f"Highly sparse training features (≥90% zeros): {', '.join(f'`{name}`' for name in sparse) or 'none'}.")
    lines.append("")
    lines.append(
        "Sentence-overlap features are expected to be constant because the retriever excludes "
        "already retrieved sentence IDs. That is a property of the retrieval pipeline, not a "
        "coding error."
    )
    lines.append("")
    lines.append("### Experiment 2 — Correlation and redundancy")
    lines.append("")
    lines.append(f"Feature pairs with |Pearson| or |Spearman| ≥ 0.90 on the training split: {len(high_pairs)}.")
    if high_pairs:
        lines.append("")
        lines.append("| Feature A | Feature B | Pearson | Spearman |")
        lines.append("|---|---|---:|---:|")
        for row in high_pairs[:20]:
            lines.append(
                f"| `{row['feature_a']}` | `{row['feature_b']}` | {_fmt(row['pearson'])} | {_fmt(row['spearman'])} |"
            )
    lines.append("")
    lines.append("### Experiment 3 — Sufficient versus insufficient states")
    lines.append("")
    top_sep = grouped.copy()
    top_sep["abs_diff"] = top_sep["mean_difference_sufficient_minus_insufficient"].abs()
    top_sep = top_sep.sort_values("abs_diff", ascending=False).head(12)
    lines.append("| Feature | Mean sufficient | Mean insufficient | Difference | Bootstrap 95% CI |")
    lines.append("|---|---:|---:|---:|---|")
    for _, row in top_sep.iterrows():
        lines.append(
            f"| `{row['feature']}` | {_fmt(row['mean_sufficient'])} | {_fmt(row['mean_insufficient'])} | "
            f"{_fmt(row['mean_difference_sufficient_minus_insufficient'])} | "
            f"[{_fmt(row['bootstrap_ci_low'])}, {_fmt(row['bootstrap_ci_high'])}] |"
        )
    lines.append("")
    lines.append("### Experiment 4 — Premature stopping risk")
    lines.append("")
    if fp_summary.get("completed") is False:
        lines.append(f"This experiment was not completed: {fp_summary.get('reason')}")
    else:
        lines.append(
            f"Training states with JEV ≥ {fp_summary.get('high_jev_threshold')}: "
            f"{fp_summary.get('train_high_jev_states')}. "
            f"Of these, {fp_summary.get('train_false_positive_states')} had incomplete gold evidence "
            f"and {fp_summary.get('train_true_positive_states')} were sufficient."
        )
        lines.append(
            f"Validation high-JEV states: {fp_summary.get('validation_high_jev_states')}; "
            f"validation high-JEV incomplete states: {fp_summary.get('validation_false_positive_states')}."
        )
        if not fp_table.empty:
            lines.append("")
            lines.append("| Feature | Mean in high-JEV incomplete states | Mean in high-JEV sufficient states | Cohen's d |")
            lines.append("|---|---:|---:|---:|")
            for _, row in fp_table.head(12).iterrows():
                lines.append(
                    f"| `{row['feature']}` | {_fmt(row['mean_false_positive'])} | "
                    f"{_fmt(row['mean_true_positive'])} | {_fmt(row['cohens_d_fp_minus_tp'])} |"
                )
            lines.append("")
            lines.append(
                "A non-zero effect size is a warning-signal candidate only. It does not by "
                "itself show that the feature prevents premature stopping."
            )
    lines.append("")
    lines.append("### Experiment 5 and Phase 6 — Complementarity and group comparisons")
    lines.append("")
    if groups.empty:
        lines.append("Diagnostic group comparisons were not completed.")
    else:
        lines.append("| Model | Validation ROC-AUC | Validation STOP F1 | Premature STOP rate among insufficient states | Insufficient-state CONTINUE recall | Replay premature STOP rate |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, row in groups.iterrows():
            lines.append(
                f"| {row['name']} | {_fmt(row.get('val_roc_auc'))} | {_fmt(row.get('val_stop_f1'))} | "
                f"{_fmt(row.get('val_premature_stop_rate_among_insufficient'))} | "
                f"{_fmt(row.get('val_continue_recall_insufficient'))} | "
                f"{_fmt(row.get('replay_premature_stop_rate'))} |"
            )
        lines.append("")
        lines.append(
            "These figures are diagnostic feature experiments, not final live RAG performance. "
            "Answer accuracy was not measured because no answer-generation stage is implemented."
        )
    if not complementarity.empty:
        lines.append("")
        lines.append("Largest validation AUC gains from adding one Stream B feature to JEV + step:")
        lines.append("")
        lines.append("| Feature | Independent AUC | JEV+step+feature AUC | Gain over JEV+step |")
        lines.append("|---|---:|---:|---:|")
        for _, row in complementarity.head(10).iterrows():
            lines.append(
                f"| `{row['feature']}` | {_fmt(row['independent_validation_auc'])} | "
                f"{_fmt(row['jev_step_feature_validation_auc'])} | "
                f"{_fmt(row['validation_auc_gain_over_jev_step'])} |"
            )
    lines.append("")
    lines.append("### Experiment 6 — Retrieval-condition robustness")
    lines.append("")
    cond = pd.read_csv(results / "experiment6_condition_behaviour.csv")
    paired = pd.read_csv(results / "experiment6_paired_condition_deltas.csv")
    lines.append(
        "Condition-specific Cohen's d for selected features, using the combined development "
        "states. Positive values mean the feature is higher in sufficient states."
    )
    lines.append("")
    lines.append("| Feature | Normal d | Distractor d | Ranking-degraded d |")
    lines.append("|---|---:|---:|---:|")
    for feature in selection.get("selected_features") or []:
        values = {}
        for condition in ("normal", "distractor", "ranking_degraded"):
            match = cond[(cond["feature"] == feature) & (cond["condition"] == condition)]
            values[condition] = None if match.empty else match.iloc[0]["cohens_d_sufficient_minus_insufficient"]
        lines.append(
            f"| `{feature}` | {_fmt(values['normal'])} | {_fmt(values['distractor'])} | {_fmt(values['ranking_degraded'])} |"
        )
    lines.append("")
    lines.append(
        "Paired validation deltas versus normal retrieval for the same questions are stored in "
        "`experiment6_paired_condition_deltas.csv`. Ranking degradation slightly reduced question-entity "
        "coverage, while distractor retrieval increased unique titles. Raw BM25 maxima rose under "
        "the distractor condition, which is why relative BM25 features were preferred."
    )
    if not paired.empty:
        raw = paired[(paired["feature"] == "bm25_max") & (paired["condition"] == "distractor")]
        if not raw.empty:
            lines.append(
                f"Mean paired distractor-minus-normal change in `bm25_max`: {_fmt(raw.iloc[0]['mean_delta_vs_normal'])}."
            )
    lines.append(
        "Paired comparisons control for question identity. They do not control for the fact that "
        "distractor retrieval uses a larger corpus."
    )
    lines.append("")
    lines.append("### Experiment 7 — Computational feasibility")
    lines.append("")
    lines.append(
        f"Mean per-step extraction time on the timing sample: {_fmt(latency.get('mean_ms'), 2)} ms; "
        f"median {_fmt(latency.get('median_ms'), 2)} ms; p95 {_fmt(latency.get('p95_ms'), 2)} ms."
    )
    embedding = latency.get("embedding_feasibility") or {}
    if embedding.get("available"):
        lines.append(
            f"MiniLM embedding feasibility timing: {_fmt(embedding.get('mean_ms_per_text'), 2)} ms per text "
            f"after a {_fmt(embedding.get('model_load_s'), 2)} s model load. Embeddings were not added "
            "to the candidate set because they were not already cached for the expanded development set."
        )
    else:
        lines.append(
            f"Embedding feasibility timing was unavailable: {embedding.get('error', 'not measured')}."
        )
    lines.append(
        "Feature extraction uses spaCy `en_core_web_sm` and per-step TF-IDF. It does not call JEV "
        "or any other LLM. Incremental updates reuse cached linguistic annotations."
    )
    lines.append("")
    lines.append("## 7. Interpretation")
    lines.append("")
    lines.append(
        "Measured observations are reported above. The interpretation below distinguishes those "
        "measurements from hypotheses about later controller behaviour."
    )
    lines.append("")
    if not groups.empty:
        lookup = {row["name"]: row for _, row in groups.iterrows()}
        lines.append("Measured diagnostic observations:")
        lines.append("")
        if "jev_alone" in lookup:
            lines.append(
                f"- JEV alone reached validation ROC-AUC {_fmt(lookup['jev_alone'].get('val_roc_auc'))}."
            )
        if "jev_plus_step" in lookup:
            lines.append(
                f"- Adding retrieval step raised validation ROC-AUC to {_fmt(lookup['jev_plus_step'].get('val_roc_auc'))}."
            )
        if "jev_plus_existing_stream_b" in lookup:
            lines.append(
                f"- The historical Stream B features reached validation ROC-AUC "
                f"{_fmt(lookup['jev_plus_existing_stream_b'].get('val_roc_auc'))}, close to JEV alone."
            )
        if "jev_plus_entity" in lookup:
            lines.append(
                f"- The entity group reached validation ROC-AUC {_fmt(lookup['jev_plus_entity'].get('val_roc_auc'))}."
            )
        compact_name = "jev_plus_compact_plus_bm25_ratio"
        if compact_name in lookup:
            lines.append(
                f"- The recommended compact Stream B set with JEV reached validation ROC-AUC "
                f"{_fmt(lookup[compact_name].get('val_roc_auc'))} and validation replay premature-stop "
                f"rate {_fmt(lookup[compact_name].get('replay_premature_stop_rate'))}."
            )
        if "jev_plus_step" in lookup and compact_name in lookup:
            lines.append(
                f"- The compact set improved validation ROC-AUC relative to JEV+step, but its "
                f"offline replay premature-stop rate "
                f"({_fmt(lookup[compact_name].get('replay_premature_stop_rate'))}) was not lower than "
                f"JEV+step ({_fmt(lookup['jev_plus_step'].get('replay_premature_stop_rate'))}). "
                "AUC gains therefore do not by themselves demonstrate fewer premature stops."
            )
        lines.append("")
    lines.append(
        "High-JEV incomplete states tended to occur earlier and with fewer accumulated entities, "
        "titles, and evidence characters than high-JEV sufficient states. That is a measured "
        "warning pattern, not proof that a later controller will eliminate premature stopping."
    )
    lines.append("")
    lines.append(
        "Hypothesis: a controller that refuses to STOP when accumulated entity and title growth "
        "remain low may reduce premature stopping. This remains a hypothesis until the later "
        "controller is trained and evaluated on sequential retrieval."
    )
    lines.append("")
    lines.append(
        "Question-entity coverage and sentence-bridge features distinguished sufficient from "
        "insufficient states in descriptive comparisons, but they added little validation AUC "
        "beyond JEV and step. spaCy also missed some HotpotQA question entities, which limits "
        "those features as live incomplete-evidence detectors."
    )
    lines.append("")
    lines.append("## 8. Recommended Stream B feature set")
    lines.append("")
    selected = selection.get("selected_features") or []
    if selected:
        lines.append("Recommended features:")
        lines.append("")
        for name in selected:
            lines.append(f"- `{name}`: {selection['selection_reasons'].get(name, '')}")
    else:
        lines.append("No compact set was retained by the selection rules.")
    lines.append("")
    lines.append("Features excluded from the recommended set are listed in `phase7_feature_selection.json`.")
    lines.append("")
    lines.append("## 9. Limitations")
    lines.append("")
    lines.append("- Labels measure annotated supporting-sentence coverage, not answer correctness.")
    lines.append("- Offline replay cannot change later retrieval after a diagnostic STOP.")
    lines.append("- spaCy NER misses some HotpotQA entities, especially titles that are not tagged as named entities.")
    lines.append("- BM25 scores change when the follow-up query changes.")
    lines.append("- Distractor construction uses gold supporting facts only to keep required evidence out of injected passages.")
    lines.append("- The sealed 500-question fresh test was not used.")
    lines.append("- Diagnostic models are not the final dual-stream controller.")
    lines.append("")
    lines.append("## 10. Implications and next steps")
    lines.append("")
    lines.append(
        "The next stage should train the dual-stream controller on training questions using JEV "
        "plus the recommended Stream B features, select any controller threshold on validation "
        "questions only, and keep the fresh test sealed until the final evaluation."
    )
    lines.append("")
    lines.append("## 11. Implementation summary")
    lines.append("")
    lines.append("Files created:")
    lines.append("")
    lines.append("- `data/expanded/stream_b_feasibility_config.yaml`")
    lines.append("- `src/stream_b_full_features.py`")
    lines.append("- `tests/test_stream_b_full_features.py`")
    lines.append("- `scripts/generate_stream_b_full_features.py`")
    lines.append("- `scripts/run_stream_b_feasibility.py`")
    lines.append("- `scripts/finalize_stream_b_feasibility.py`")
    lines.append("- `scripts/write_stream_b_feasibility_report.py`")
    lines.append("- `outputs/expanded/trajectories/` development trajectories for train and validation")
    lines.append("- `outputs/expanded/jev_scores/` cached JEV scores for train and validation")
    lines.append("- `outputs/expanded/stream_b_feasibility/` feature tables, results, and plots")
    lines.append("- `reports/stream_b_feature_feasibility_report.md`")
    lines.append("")
    lines.append("Files modified:")
    lines.append("")
    lines.append("- None of the historical prototype, Step 5 Stream B extractor, JEV thresholds, or saved controllers were overwritten.")
    lines.append("- `outputs/expanded/trajectories/manifest.json` was written so later preservation checks could hash the newly generated trajectories.")
    lines.append("")
    lines.append(
        f"Questions processed: 1000 training and 300 validation. Trajectories processed: "
        f"{manifest['n_trajectories']}. Retrieval states processed: {manifest['n_states']}."
    )
    lines.append(
        "Tests completed: 6 new Stream B full-feature tests, 15 existing Step 5 Stream B tests, "
        "trajectory validation, JEV score validation, and a 48-state real-trajectory prefix check."
    )
    lines.append(
        "Unavailable or limited experiments: MiniLM embeddings were timed but not added as features "
        "because they were not cached for the expanded set. Answer accuracy was not measured. "
        "The sealed fresh test was not evaluated."
    )
    lines.append("")
    lines.append("Measured outputs used in this report:")
    lines.append("")
    lines.append("- `outputs/expanded/stream_b_feasibility/features/`")
    lines.append("- `outputs/expanded/stream_b_feasibility/results/`")
    lines.append("- `outputs/expanded/stream_b_feasibility/plots/`")
    lines.append("")

    report_path = reports_dir / "stream_b_feature_feasibility_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(
        out / "report_manifest.json",
        {
            "report_path": str(report_path.relative_to(ROOT)),
            "selected_features": selected,
            "sealed_fresh_test_loaded": False,
        },
    )
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
