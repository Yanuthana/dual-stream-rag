"""Fit compact Stream B combinations and write Step 6 selection outputs.

This script uses already generated development feature tables. It fits
diagnostic models on training questions and evaluates them on validation
questions. It does not train the final controller or load the sealed test set.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_stream_b_feasibility import (
    fit_diagnostic,
    json_safe,
    load_feature_frame,
    save_plots,
    sequential_replay,
)
from src.development_trajectories import resolve_path, write_json
from src.stream_b_full_features import load_feasibility_config, output_root

ROOT = Path(__file__).resolve().parents[1]

COMPACT_CANDIDATES = {
    "compact_entity_titles": [
        "entity_accum_unique_count",
        "n_unique_titles",
    ],
    "compact_entity_titles_keywords": [
        "entity_accum_unique_count",
        "n_unique_titles",
        "question_keyword_coverage",
    ],
    "compact_plus_bm25_ratio": [
        "entity_accum_unique_count",
        "n_unique_titles",
        "question_keyword_coverage",
        "bm25_mean_ratio_to_first",
    ],
    "compact_plus_question_entities": [
        "entity_accum_unique_count",
        "n_unique_titles",
        "question_keyword_coverage",
        "bm25_mean_ratio_to_first",
        "question_entity_coverage",
    ],
}


def evaluate_set(train, validation, name, features, max_iter):
    result = fit_diagnostic(train, validation, features, max_iter=max_iter)
    replay = sequential_replay(validation, result["validation_probabilities"])
    return {
        "name": name,
        "feature_names": features,
        "usable_feature_names": result.get("usable_feature_names"),
        "skipped": result.get("skipped", False),
        "train": result.get("train"),
        "validation": result.get("validation") or {},
        "validation_replay": replay,
        "coefficients": result.get("coefficients"),
    }


def main() -> None:
    cfg = load_feasibility_config()
    out = output_root(cfg)
    results_dir = out / "results"
    plots_dir = resolve_path(cfg["outputs"]["plots_dir"])
    train = load_feature_frame(out / "features" / "train_features.jsonl")
    validation = load_feature_frame(out / "features" / "validation_features.jsonl")
    train["jev_score"] = train["jev_score"].astype(float)
    validation["jev_score"] = validation["jev_score"].astype(float)
    max_iter = int(cfg["diagnostics"]["logistic_max_iter"])

    compact_results = []
    for name, stream_b in COMPACT_CANDIDATES.items():
        compact_results.append(
            evaluate_set(train, validation, f"jev_plus_{name}", ["jev_score"] + stream_b, max_iter)
        )
        compact_results.append(
            evaluate_set(
                train,
                validation,
                f"jev_step_plus_{name}",
                ["jev_score", "retrieval_step"] + stream_b,
                max_iter,
            )
        )

    previous = pd.read_csv(results_dir / "phase6_feature_group_comparisons.csv")
    previous = previous[
        ~previous["name"].isin(
            [
                "jev_plus_selected",
                "jev_step_plus_selected",
            ]
        )
        & ~previous["name"].str.contains("compact_")
    ]
    compact_table = pd.DataFrame(
        [
            {
                "name": row["name"],
                **{f"val_{k}": v for k, v in (row.get("validation") or {}).items()},
                **{
                    f"replay_{k}": v
                    for k, v in (row.get("validation_replay") or {}).items()
                    if k != "note"
                },
            }
            for row in compact_results
        ]
    )
    combined = pd.concat([previous, compact_table], ignore_index=True)
    combined.to_csv(results_dir / "phase6_feature_group_comparisons.csv", index=False)
    write_json(results_dir / "phase6_compact_combinations.json", json_safe(compact_results))

    # Prefer the compact JEV combination with the best validation AUC. If a
    # smaller set is within 0.001 AUC and 0.005 replay premature-stop rate,
    # keep the smaller set.
    jev_rows = [row for row in compact_results if row["name"].startswith("jev_plus_compact")]
    best = max(jev_rows, key=lambda row: row["validation"]["roc_auc"])
    eligible = [
        row
        for row in jev_rows
        if best["validation"]["roc_auc"] - row["validation"]["roc_auc"] <= 0.001
        and row["validation_replay"]["premature_stop_rate"]
        <= best["validation_replay"]["premature_stop_rate"] + 0.005
    ]
    eligible.sort(key=lambda row: (len(row["feature_names"]), -row["validation"]["roc_auc"]))
    chosen = eligible[0]
    selected = [name for name in chosen["feature_names"] if name != "jev_score"]

    dist = pd.read_csv(results_dir / "experiment1_feature_distributions.csv")
    train_dist = dist[dist["split"] == "train"]
    complementarity = pd.read_csv(results_dir / "experiment5_complementarity.csv")
    fp_table = pd.read_csv(results_dir / "experiment4_jev_false_positive_analysis.csv")
    grouped = pd.read_csv(results_dir / "experiment3_sufficient_vs_insufficient.csv")
    latency = json.loads((results_dir / "experiment7_computational_feasibility.json").read_text())
    pearson = pd.read_csv(results_dir / "experiment2_pearson_correlation.csv", index_col=0)

    rejected = {}
    for feature in train_dist["feature"]:
        if feature in selected:
            continue
        row = train_dist[train_dist["feature"] == feature].iloc[0]
        gain_row = complementarity[complementarity["feature"] == feature]
        gain = float(gain_row.iloc[0]["validation_auc_gain_over_jev_step"]) if not gain_row.empty else None
        if bool(row["constant"]):
            rejected[feature] = "Constant because the retriever never re-returns a previously retrieved sentence ID."
        elif feature.startswith("prototype_"):
            rejected[feature] = "Prototype alias or historical Stream B feature that did not outperform the compact set."
        elif feature == "retrieval_step":
            rejected[feature] = "Retained as a controller baseline, not as a Stream B progress feature."
        elif feature in {
            "n_unique_sentences",
            "accum_evidence_chars",
            "remaining_unseen_sentences",
        }:
            rejected[feature] = "Volume proxy that is largely redundant with retrieval step or condition-specific corpus size."
        elif feature in {
            "unresolved_question_entity_ratio",
            "unresolved_question_entity_count",
            "question_entity_coverage",
            "sentence_bridge_count",
            "cross_document_entity_ratio",
        }:
            rejected[feature] = (
                "Interpretable incomplete-evidence signal, but it added little diagnostic "
                "value beyond JEV and step, and spaCy often misses HotpotQA question entities."
            )
        elif gain is not None and gain < 0.001:
            rejected[feature] = f"Validation AUC gain over JEV+step was only {gain:.4f}."
        else:
            rejected[feature] = "Not retained in the compact set after redundancy, robustness, and cost review."

    reasons = {
        "entity_accum_unique_count": (
            "Largest single-feature validation AUC gain over JEV+step, strong separation of "
            "sufficient and insufficient states, and a clear high-JEV incomplete-evidence warning: "
            "false-positive states have fewer accumulated entities."
        ),
        "n_unique_titles": (
            "Captures multi-document evidence growth, remains informative across retrieval "
            "conditions, and is not equivalent to sentence count because later steps can revisit a title."
        ),
        "question_keyword_coverage": (
            "Question-to-evidence lexical coverage stays higher in sufficient states under all "
            "three retrieval conditions and is cheaper than another model inference."
        ),
        "bm25_mean_ratio_to_first": (
            "Relative BM25 change is more meaningful than raw cross-query score comparison and "
            "added complementary diagnostic value beyond JEV and step."
        ),
        "question_entity_coverage": (
            "Retained only if the compact combination search showed a validation benefit."
        ),
    }

    selection = {
        "selected_features": selected,
        "selection_rule": (
            "Choose the compact JEV combination with the best validation AUC, then prefer a "
            "smaller set if it is within 0.001 AUC and 0.005 replay premature-stop rate."
        ),
        "chosen_diagnostic_model": chosen["name"],
        "chosen_validation_auc": chosen["validation"]["roc_auc"],
        "chosen_replay_premature_stop_rate": chosen["validation_replay"]["premature_stop_rate"],
        "selection_reasons": {name: reasons.get(name, "") for name in selected},
        "rejected_features": rejected,
        "constant_features": train_dist[train_dist["constant"]]["feature"].tolist(),
        "near_constant_features": train_dist[train_dist["near_constant"]]["feature"].tolist(),
        "highly_sparse_features": train_dist[train_dist["highly_sparse"]]["feature"].tolist(),
        "mean_extraction_ms": latency.get("mean_ms"),
        "notes": [
            "Selection used training fits and validation evaluation only.",
            "The sealed fresh test was not used.",
            "These diagnostic models are not the final dual-stream controller.",
        ],
    }
    write_json(results_dir / "phase7_feature_selection.json", json_safe(selection))

    group_results = []
    for _, row in combined.iterrows():
        group_results.append(
            {
                "name": row["name"],
                "validation": {"roc_auc": row.get("val_roc_auc")},
            }
        )
    plots = save_plots(
        plots_dir,
        train,
        validation,
        pearson,
        group_results,
        fp_table,
        latency,
        selected,
    )
    summary = {
        "n_train_questions": int(train["question_id"].nunique()),
        "n_validation_questions": int(validation["question_id"].nunique()),
        "n_train_states": int(len(train)),
        "n_validation_states": int(len(validation)),
        "jev_available": True,
        "selected_features": selected,
        "plots": plots,
        "sealed_fresh_test_loaded": False,
        "final_controller_trained": False,
        "jev_thresholds_changed": False,
        "compact_comparison": [
            {
                "name": row["name"],
                "validation_auc": row["validation"]["roc_auc"],
                "replay_premature_stop_rate": row["validation_replay"]["premature_stop_rate"],
            }
            for row in compact_results
        ],
    }
    write_json(results_dir / "feasibility_summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), indent=2))


if __name__ == "__main__":
    main()
