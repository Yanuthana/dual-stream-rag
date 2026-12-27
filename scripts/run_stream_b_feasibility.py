"""Run Step 6 Stream B feature feasibility experiments on development data.

Diagnostic models are fitted on training questions and evaluated on validation
questions. The sealed fresh test is never loaded. This script does not train
the final controller or retune JEV thresholds.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, resolve_path, write_json
from src.stream_b_features import LinguisticCache, original_bm25_scores
from src.stream_b_full_features import (
    EXISTING_STREAM_B_FEATURES,
    FEATURE_GROUPS,
    GROUP_FEATURES,
    STREAM_B_FULL_FEATURE_NAMES,
    FullStreamBFeatureExtractor,
    load_feasibility_config,
    output_root,
    runtime_view,
)

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("normal", "distractor", "ranking_degraded")


def load_feature_frame(path: Path) -> pd.DataFrame:
    rows = []
    for row in load_jsonl(path):
        payload = {
            "question_id": row["question_id"],
            "split": row["split"],
            "condition": row["condition"],
            "step": int(row["step"]),
            "jev_score": row.get("jev_score"),
            "label_stop": int(row["label_stop"]),
            "evidence_sufficient": bool(row["evidence_sufficient"]),
            "coverage_ratio": float(row["coverage_ratio"]),
            "question_type": row.get("question_type"),
        }
        payload.update(row["stream_b"])
        rows.append(payload)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No feature rows in {path}")
    return frame


def finite_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def feature_distribution_table(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    records = []
    n = len(frame)
    for name in STREAM_B_FULL_FEATURE_NAMES:
        values = finite_series(frame[name])
        missing = float(values.isna().mean() * 100.0)
        clean = values.dropna()
        unique = int(clean.nunique())
        zero_pct = float((clean == 0).mean() * 100.0) if len(clean) else 100.0
        std = float(clean.std(ddof=0)) if len(clean) else 0.0
        records.append(
            {
                "split": split_name,
                "feature": name,
                "group": FEATURE_GROUPS[name],
                "n": n,
                "min": float(clean.min()) if len(clean) else None,
                "max": float(clean.max()) if len(clean) else None,
                "mean": float(clean.mean()) if len(clean) else None,
                "std": std,
                "median": float(clean.median()) if len(clean) else None,
                "variance": float(clean.var(ddof=0)) if len(clean) else None,
                "missing_pct": missing,
                "n_unique": unique,
                "zero_pct": zero_pct,
                "constant": unique <= 1,
                "near_constant": unique <= 2 or std < 1e-6,
                "highly_sparse": zero_pct >= 90.0,
            }
        )
    return pd.DataFrame(records)


def correlation_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    data = frame[STREAM_B_FULL_FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    pearson = data.corr(method="pearson")
    spearman = data.corr(method="spearman")
    pairs = []
    names = STREAM_B_FULL_FEATURE_NAMES
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            p = pearson.loc[left, right]
            s = spearman.loc[left, right]
            if pd.isna(p) and pd.isna(s):
                continue
            abs_p = abs(float(p)) if pd.notna(p) else 0.0
            abs_s = abs(float(s)) if pd.notna(s) else 0.0
            if max(abs_p, abs_s) >= 0.90:
                pairs.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "pearson": None if pd.isna(p) else float(p),
                        "spearman": None if pd.isna(s) else float(s),
                        "group_a": FEATURE_GROUPS[left],
                        "group_b": FEATURE_GROUPS[right],
                    }
                )
    pairs.sort(key=lambda row: max(abs(row["pearson"] or 0.0), abs(row["spearman"] or 0.0)), reverse=True)
    return pearson, spearman, pairs


def _question_aggregates(frame: pd.DataFrame, feature: str) -> dict[str, tuple[float, int, float, int]]:
    aggregates: dict[str, tuple[float, int, float, int]] = {}
    for qid, group in frame.groupby("question_id"):
        sufficient = group[group["evidence_sufficient"]][feature]
        insufficient = group[~group["evidence_sufficient"]][feature]
        aggregates[str(qid)] = (
            float(sufficient.sum()) if len(sufficient) else 0.0,
            int(len(sufficient)),
            float(insufficient.sum()) if len(insufficient) else 0.0,
            int(len(insufficient)),
        )
    return aggregates


def grouped_mean_difference(
    frame: pd.DataFrame,
    feature: str,
    n_boot: int,
    seed: int,
    aggregates: dict[str, tuple[float, int, float, int]] | None = None,
) -> dict[str, Any]:
    sufficient = frame[frame["evidence_sufficient"]]
    insufficient = frame[~frame["evidence_sufficient"]]
    mean_s = float(sufficient[feature].mean()) if len(sufficient) else None
    mean_i = float(insufficient[feature].mean()) if len(insufficient) else None
    diff = None if mean_s is None or mean_i is None else mean_s - mean_i

    question_ids = np.array(sorted(frame["question_id"].unique()))
    stats = aggregates or _question_aggregates(frame, feature)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        sampled = rng.choice(question_ids, size=len(question_ids), replace=True)
        sum_s = n_s = sum_i = n_i = 0.0
        for qid in sampled:
            s_sum, s_n, i_sum, i_n = stats[str(qid)]
            sum_s += s_sum
            n_s += s_n
            sum_i += i_sum
            n_i += i_n
        if n_s == 0 or n_i == 0:
            continue
        boot.append((sum_s / n_s) - (sum_i / n_i))
    if boot:
        lo, hi = np.percentile(boot, [2.5, 97.5])
    else:
        lo = hi = None
    return {
        "feature": feature,
        "group": FEATURE_GROUPS[feature],
        "mean_sufficient": mean_s,
        "mean_insufficient": mean_i,
        "median_sufficient": float(sufficient[feature].median()) if len(sufficient) else None,
        "median_insufficient": float(insufficient[feature].median()) if len(insufficient) else None,
        "mean_difference_sufficient_minus_insufficient": diff,
        "bootstrap_ci_low": None if lo is None else float(lo),
        "bootstrap_ci_high": None if hi is None else float(hi),
        "n_sufficient_states": int(len(sufficient)),
        "n_insufficient_states": int(len(insufficient)),
        "n_questions": int(frame["question_id"].nunique()),
    }


def cohens_d(left: pd.Series, right: pd.Series) -> float | None:
    if len(left) < 2 or len(right) < 2:
        return None
    var_l = float(left.var(ddof=1))
    var_r = float(right.var(ddof=1))
    pooled = math.sqrt(((len(left) - 1) * var_l + (len(right) - 1) * var_r) / (len(left) + len(right) - 2))
    if pooled == 0:
        return 0.0
    return float((left.mean() - right.mean()) / pooled)


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(child) for key, child in value.items()}
    if isinstance(value, list):
        return [json_safe(child) for child in value]
    if isinstance(value, tuple):
        return [json_safe(child) for child in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def diagnostic_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    insufficient = y_true == 0
    premature = ((y_pred == 1) & insufficient).sum()
    n_insufficient = int(insufficient.sum())
    metrics = {
        "n": int(len(y_true)),
        "stop_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "stop_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "stop_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "continue_recall_insufficient": float(recall_score(1 - y_true, 1 - y_pred, zero_division=0)),
        "premature_stop_rate_among_insufficient": float(premature / n_insufficient) if n_insufficient else 0.0,
        "false_sufficient_rate": float(premature / n_insufficient) if n_insufficient else 0.0,
        "predicted_stop_rate": float(y_pred.mean()) if len(y_pred) else 0.0,
    }
    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = None
    return metrics


def fit_diagnostic(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_names: list[str],
    max_iter: int,
) -> dict[str, Any]:
    usable = [name for name in feature_names if train[name].nunique(dropna=True) > 1]
    if not usable:
        return {
            "feature_names": feature_names,
            "usable_feature_names": [],
            "skipped": True,
            "reason": "all features constant on training data",
        }
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[usable].astype(float))
    x_val = scaler.transform(validation[usable].astype(float))
    model = LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )
    model.fit(x_train, train["label_stop"].to_numpy())
    train_prob = model.predict_proba(x_train)[:, 1]
    val_prob = model.predict_proba(x_val)[:, 1]
    coefficients = {
        name: float(coef) for name, coef in zip(usable, model.coef_[0])
    }
    return {
        "feature_names": feature_names,
        "usable_feature_names": usable,
        "skipped": False,
        "intercept": float(model.intercept_[0]),
        "coefficients": coefficients,
        "train": diagnostic_metrics(train["label_stop"].to_numpy(), train_prob),
        "validation": diagnostic_metrics(validation["label_stop"].to_numpy(), val_prob),
        "validation_probabilities": val_prob,
        "model": model,
        "scaler": scaler,
    }


def sequential_replay(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    work = frame.copy()
    work["prob"] = probabilities
    premature = 0
    successful_early = 0
    never_stop_complete = 0
    loops = []
    n_questions = 0
    for (_, _), group in work.groupby(["question_id", "condition"], sort=False):
        n_questions += 1
        ordered = group.sort_values("step")
        stopped = False
        stop_step = int(ordered["step"].max())
        stop_sufficient = bool(ordered.iloc[-1]["evidence_sufficient"])
        for _, row in ordered.iterrows():
            if row["prob"] >= threshold:
                stopped = True
                stop_step = int(row["step"])
                stop_sufficient = bool(row["evidence_sufficient"])
                break
        loops.append(stop_step + 1)
        if stopped and not stop_sufficient:
            premature += 1
        if stopped and stop_sufficient and stop_step < int(ordered["step"].max()):
            successful_early += 1
        if (not stopped) and bool(ordered.iloc[-1]["evidence_sufficient"]):
            never_stop_complete += 1
    return {
        "n_trajectories": n_questions,
        "premature_stop_rate": premature / n_questions if n_questions else 0.0,
        "successful_early_stop_rate": successful_early / n_questions if n_questions else 0.0,
        "avg_retrieval_loops": float(np.mean(loops)) if loops else 0.0,
        "complete_but_never_stopped_rate": never_stop_complete / n_questions if n_questions else 0.0,
        "note": "Offline replay on frozen trajectories. Early stopping cannot change later retrieval.",
    }


def condition_feature_table(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for condition, group in frame.groupby("condition"):
        for feature in STREAM_B_FULL_FEATURE_NAMES:
            sufficient = group[group["evidence_sufficient"]][feature]
            insufficient = group[~group["evidence_sufficient"]][feature]
            records.append(
                {
                    "condition": condition,
                    "feature": feature,
                    "group": FEATURE_GROUPS[feature],
                    "mean": float(group[feature].mean()),
                    "std": float(group[feature].std(ddof=0)),
                    "mean_sufficient": float(sufficient.mean()) if len(sufficient) else None,
                    "mean_insufficient": float(insufficient.mean()) if len(insufficient) else None,
                    "cohens_d_sufficient_minus_insufficient": cohens_d(sufficient, insufficient),
                    "n_states": int(len(group)),
                    "n_questions": int(group["question_id"].nunique()),
                }
            )
    return pd.DataFrame(records)


def paired_condition_deltas(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    records = []
    normal = frame[frame["condition"] == "normal"]
    for condition in ("distractor", "ranking_degraded"):
        other = frame[frame["condition"] == condition]
        merged = normal.merge(
            other,
            on=["question_id", "step"],
            suffixes=("_normal", f"_{condition}"),
        )
        for feature in features:
            delta = merged[f"{feature}_{condition}"] - merged[f"{feature}_normal"]
            records.append(
                {
                    "condition": condition,
                    "feature": feature,
                    "n_paired_states": int(len(merged)),
                    "mean_delta_vs_normal": float(delta.mean()) if len(delta) else None,
                    "median_delta_vs_normal": float(delta.median()) if len(delta) else None,
                }
            )
    return pd.DataFrame(records)


def measure_latency(cfg: dict[str, Any], n_questions: int = 30) -> dict[str, Any]:
    traj_path = resolve_path(cfg["trajectory_root"]) / "train" / "normal" / "trajectories.jsonl"
    trajectories = load_jsonl(traj_path)[:n_questions]
    cache = LinguisticCache(cfg["spacy"]["model"])
    extractor = FullStreamBFeatureExtractor(cfg, cache=cache)
    latencies = []
    evidence_sizes = []
    rss_before = _rss_mb()
    for trajectory in trajectories:
        extractor.reset(trajectory["runtime"]["question"])
        view = runtime_view(trajectory)
        for step in view["steps"]:
            t0 = time.perf_counter()
            extractor.update(
                step=int(step["step"]),
                query=step.get("query") or "",
                new_texts=list(step.get("retrieved_document_texts") or []),
                new_sentence_ids=list(step.get("retrieved_sentence_ids") or []),
                new_titles=list(step.get("retrieved_document_titles") or []),
                bm25_scores=original_bm25_scores(step),
                accumulated_texts=[
                    item.get("text") or "" for item in (step.get("accumulated_sentences") or [])
                ],
                accumulated_sentence_ids=list(step.get("accumulated_sentence_ids") or []),
                accumulated_titles=list(step.get("accumulated_document_titles") or []),
                remaining_unseen_sentences=step.get("remaining_sentences_after_step"),
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            evidence_sizes.append(len(step.get("accumulated_sentences") or []))
    rss_after = _rss_mb()

    unique_texts = []
    seen = set()
    for trajectory in trajectories:
        unique_texts.append(trajectory["runtime"]["question"])
        for step in trajectory["runtime"]["steps"]:
            for text in step.get("retrieved_document_texts") or []:
                if text not in seen:
                    seen.add(text)
                    unique_texts.append(text)
    cold_cache = LinguisticCache(cfg["spacy"]["model"])
    t_spacy = time.perf_counter()
    for text in unique_texts:
        cold_cache.annotate(text)
    spacy_s = time.perf_counter() - t_spacy

    embedding = {"available": False}
    try:
        from sentence_transformers import SentenceTransformer

        sample_texts = unique_texts[:40]
        t0 = time.perf_counter()
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        load_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        model.encode(sample_texts, show_progress_bar=False)
        encode_s = time.perf_counter() - t1
        embedding = {
            "available": True,
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "n_sample_texts": len(sample_texts),
            "model_load_s": load_s,
            "encode_s": encode_s,
            "mean_ms_per_text": (encode_s / max(1, len(sample_texts))) * 1000.0,
            "note": "Embeddings are not cached for the expanded development set. This is a feasibility timing only.",
        }
    except Exception as exc:  # noqa: BLE001
        embedding = {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    latency_by_size = []
    for size in sorted(set(evidence_sizes)):
        values = [lat for lat, evid in zip(latencies, evidence_sizes) if evid == size]
        latency_by_size.append(
            {
                "accumulated_sentences": size,
                "n": len(values),
                "mean_ms": float(np.mean(values)),
                "median_ms": float(np.median(values)),
            }
        )
    return {
        "n_questions": len(trajectories),
        "n_states": len(latencies),
        "mean_ms": float(np.mean(latencies)) if latencies else None,
        "median_ms": float(np.median(latencies)) if latencies else None,
        "p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
        "max_ms": float(np.max(latencies)) if latencies else None,
        "rss_mb_before": rss_before,
        "rss_mb_after": rss_after,
        "spacy_unique_annotation_s": spacy_s,
        "n_unique_texts": len(unique_texts),
        "latency_by_accumulated_sentences": latency_by_size,
        "embedding_feasibility": embedding,
        "limitations": [
            "Timings were measured on a 30-question normal-condition training sample.",
            "spaCy annotations were cached after the first occurrence of each text.",
            "The first-call model load cost is excluded from per-step latency after warmup.",
        ],
    }


def _rss_mb() -> float:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def save_plots(
    plots_dir: Path,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    pearson: pd.DataFrame,
    group_results: list[dict[str, Any]],
    fp_table: pd.DataFrame,
    latency: dict[str, Any],
    selected_features: list[str],
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    written = []

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    plot_features = [
        "entity_accum_unique_count",
        "n_unique_titles",
        "question_keyword_coverage",
        "bm25_mean_ratio_to_first",
        "question_entity_coverage",
        "tfidf_novelty_mean",
    ]
    for axis, feature in zip(axes.ravel(), plot_features):
        sufficient = validation[validation["evidence_sufficient"]][feature]
        insufficient = validation[~validation["evidence_sufficient"]][feature]
        axis.hist(insufficient, bins=20, alpha=0.6, label="insufficient", density=True)
        axis.hist(sufficient, bins=20, alpha=0.6, label="sufficient", density=True)
        axis.set_title(feature)
        axis.legend(fontsize=8)
    fig.suptitle("Validation feature distributions by evidence sufficiency")
    fig.tight_layout()
    path = plots_dir / "feature_distribution_comparisons.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    fig, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(pearson.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    axis.set_xticks(range(len(pearson.columns)))
    axis.set_yticks(range(len(pearson.index)))
    axis.set_xticklabels(pearson.columns, rotation=90, fontsize=6)
    axis.set_yticklabels(pearson.index, fontsize=6)
    fig.colorbar(image, ax=axis, fraction=0.046)
    axis.set_title("Training-set Pearson correlation of candidate Stream B features")
    fig.tight_layout()
    path = plots_dir / "feature_correlation_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    if not fp_table.empty:
        fig, axis = plt.subplots(figsize=(10, 6))
        ordered = fp_table.sort_values("abs_cohens_d", ascending=True).tail(12)
        axis.barh(ordered["feature"], ordered["cohens_d_fp_minus_tp"])
        axis.set_xlabel("Cohen's d: JEV false-positive minus true-positive high-JEV states")
        axis.set_title("Feature separation in high-JEV incomplete versus complete evidence")
        fig.tight_layout()
        path = plots_dir / "jev_false_positive_feature_analysis.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path.relative_to(ROOT)))

    fig, axis = plt.subplots(figsize=(10, 5))
    labels = [row["name"] for row in group_results]
    aucs = [row["validation"].get("roc_auc") or 0.0 for row in group_results]
    axis.bar(range(len(labels)), aucs)
    axis.set_xticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("Validation ROC-AUC")
    axis.set_ylim(0.84, 0.90)
    axis.set_title("Diagnostic STOP/CONTINUE performance by feature set")
    fig.tight_layout()
    path = plots_dir / "feature_group_performance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    fig, axis = plt.subplots(figsize=(8, 4.5))
    sizes = [row["accumulated_sentences"] for row in latency["latency_by_accumulated_sentences"]]
    means = [row["mean_ms"] for row in latency["latency_by_accumulated_sentences"]]
    axis.plot(sizes, means, marker="o")
    axis.set_xlabel("Accumulated sentences")
    axis.set_ylabel("Mean feature extraction time (ms)")
    axis.set_title("Stream B extraction latency versus accumulated evidence size")
    fig.tight_layout()
    path = plots_dir / "feature_extraction_latency.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(str(path.relative_to(ROOT)))

    if selected_features:
        fig, axes = plt.subplots(1, len(selected_features), figsize=(4 * len(selected_features), 4))
        if len(selected_features) == 1:
            axes = [axes]
        for axis, feature in zip(axes, selected_features):
            data = [
                validation[(validation["condition"] == condition) & (~validation["evidence_sufficient"])][feature]
                for condition in CONDITIONS
            ]
            axis.boxplot(data, tick_labels=list(CONDITIONS))
            axis.set_title(feature)
            axis.tick_params(axis="x", rotation=20)
        fig.suptitle("Selected features on insufficient validation states by condition")
        fig.tight_layout()
        path = plots_dir / "selected_features_by_condition.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(str(path.relative_to(ROOT)))
    return written


def select_features(
    dist: pd.DataFrame,
    grouped: pd.DataFrame,
    fp_table: pd.DataFrame,
    group_results: list[dict[str, Any]],
    complementarity: pd.DataFrame,
    latency: dict[str, Any],
) -> dict[str, Any]:
    constant = set(dist[dist["constant"]]["feature"])
    near_constant = set(dist[dist["near_constant"]]["feature"])
    sparse = set(dist[dist["highly_sparse"]]["feature"])

    ranked = complementarity.sort_values("validation_auc_gain_over_jev_step", ascending=False)
    fp_ranked = fp_table.sort_values("abs_cohens_d", ascending=False) if not fp_table.empty else fp_table

    selected = []
    reasons = {}
    rejected = {}

    # Always keep a small, live-feasible core if experiments support it.
    candidates_in_order = [
        "unresolved_question_entity_ratio",
        "question_entity_coverage",
        "n_unique_titles",
        "sentence_bridge_count",
        "tfidf_question_evidence_similarity",
        "tfidf_novelty_mean",
        "cross_document_entity_ratio",
        "question_keyword_coverage",
        "entity_new_count",
        "bm25_top_margin",
        "previously_seen_title_ratio",
        "retrieval_step",
    ]

    auc_gain = {
        row["feature"]: row["validation_auc_gain_over_jev_step"]
        for _, row in complementarity.iterrows()
    }
    fp_effect = {
        row["feature"]: row["abs_cohens_d"]
        for _, row in fp_ranked.iterrows()
    } if not fp_table.empty else {}

    for feature in candidates_in_order:
        if feature in constant:
            rejected[feature] = "Constant on the training split."
            continue
        gain = auc_gain.get(feature, 0.0) or 0.0
        effect = fp_effect.get(feature, 0.0) or 0.0
        group_row = grouped[grouped["feature"] == feature]
        ci_excludes_zero = False
        if not group_row.empty:
            lo = group_row.iloc[0]["bootstrap_ci_low"]
            hi = group_row.iloc[0]["bootstrap_ci_high"]
            ci_excludes_zero = lo is not None and hi is not None and (hi < 0 or lo > 0)
        useful = gain >= 0.005 or effect >= 0.20 or ci_excludes_zero
        redundant_with_selected = False
        if feature == "question_entity_coverage" and "unresolved_question_entity_ratio" in selected:
            redundant_with_selected = True
        if feature == "retrieval_step" and "n_unique_titles" in selected:
            # step index is a baseline, not automatically selected into Stream B
            rejected[feature] = (
                "Kept as a controller baseline rather than a Stream B progress feature. "
                "A larger step index does not mean evidence is sufficient."
            )
            continue
        if useful and not redundant_with_selected and len(selected) < 6:
            selected.append(feature)
            reasons[feature] = (
                f"Retained because validation AUC gain over JEV+step was {gain:.4f}, "
                f"high-JEV false-positive |d| was {effect:.3f}, "
                f"and grouped sufficiency difference CI excluded zero: {ci_excludes_zero}."
            )
        elif redundant_with_selected:
            rejected[feature] = "Redundant with unresolved_question_entity_ratio."
        else:
            rejected[feature] = (
                f"Not retained: AUC gain {gain:.4f}, high-JEV |d| {effect:.3f}, "
                f"grouped CI excludes zero: {ci_excludes_zero}."
            )

    for feature in STREAM_B_FULL_FEATURE_NAMES:
        if feature in selected or feature in rejected:
            continue
        if feature in constant:
            rejected[feature] = "Constant on the training split."
        elif feature.startswith("prototype_"):
            rejected[feature] = "Prototype alias of a candidate already evaluated in the new groups."
        elif feature in near_constant:
            rejected[feature] = "Near-constant on the training split."
        elif feature in sparse and (auc_gain.get(feature, 0.0) or 0.0) < 0.005:
            rejected[feature] = "Highly sparse and did not add diagnostic value beyond JEV and step."
        else:
            rejected[feature] = "Did not enter the compact set after complementarity, redundancy, and cost review."

    if not selected:
        # Fall back to the strongest complementary features rather than an empty set.
        for _, row in ranked.iterrows():
            feature = row["feature"]
            if feature in constant or feature == "retrieval_step" or feature.startswith("prototype_"):
                continue
            selected.append(feature)
            reasons[feature] = "Fallback selection from complementarity ranking because the primary rules retained none."
            if len(selected) == 4:
                break

    return {
        "selected_features": selected,
        "selection_reasons": reasons,
        "rejected_features": rejected,
        "constant_features": sorted(constant),
        "near_constant_features": sorted(near_constant),
        "highly_sparse_features": sorted(sparse),
        "mean_extraction_ms": latency.get("mean_ms"),
        "group_validation_auc": {
            row["name"]: row["validation"].get("roc_auc") for row in group_results
        },
    }


def main() -> None:
    cfg = load_feasibility_config()
    out = output_root(cfg)
    feature_dir = out / "features"
    results_dir = out / "results"
    plots_dir = resolve_path(cfg["outputs"]["plots_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    train = load_feature_frame(feature_dir / "train_features.jsonl")
    validation = load_feature_frame(feature_dir / "validation_features.jsonl")
    if set(train["split"].unique()) != {"train"} or set(validation["split"].unique()) != {"validation"}:
        raise RuntimeError("Feature files are not split-pure.")
    if train["question_id"].isin(validation["question_id"]).any():
        raise RuntimeError("Train and validation question ids overlap.")

    n_boot = int(cfg["diagnostics"]["bootstrap_iterations"])
    high_jev = float(cfg["diagnostics"]["high_jev_threshold"])
    max_iter = int(cfg["diagnostics"]["logistic_max_iter"])

    dist_train = feature_distribution_table(train, "train")
    dist_val = feature_distribution_table(validation, "validation")
    dist = pd.concat([dist_train, dist_val], ignore_index=True)
    dist.to_csv(results_dir / "experiment1_feature_distributions.csv", index=False)
    print("completed experiment 1", flush=True)

    pearson, spearman, high_pairs = correlation_tables(train)
    pearson.to_csv(results_dir / "experiment2_pearson_correlation.csv")
    spearman.to_csv(results_dir / "experiment2_spearman_correlation.csv")
    write_json(results_dir / "experiment2_high_correlation_pairs.json", high_pairs)
    print("completed experiment 2", flush=True)

    grouped_rows = []
    for feature in STREAM_B_FULL_FEATURE_NAMES:
        grouped_rows.append(
            grouped_mean_difference(
                train,
                feature,
                n_boot=n_boot,
                seed=42,
                aggregates=_question_aggregates(train, feature),
            )
        )
    grouped = pd.DataFrame(grouped_rows)
    grouped.to_csv(results_dir / "experiment3_sufficient_vs_insufficient.csv", index=False)
    print("completed experiment 3", flush=True)

    jev_available = train["jev_score"].notna().all() and validation["jev_score"].notna().all()
    fp_records = []
    if jev_available:
        high = train[train["jev_score"] >= high_jev]
        fp = high[~high["evidence_sufficient"]]
        tp = high[high["evidence_sufficient"]]
        for feature in STREAM_B_FULL_FEATURE_NAMES + ["jev_score"]:
            left = fp[feature]
            right = tp[feature]
            d = cohens_d(left, right)
            fp_records.append(
                {
                    "feature": feature,
                    "n_false_positive_states": int(len(fp)),
                    "n_true_positive_states": int(len(tp)),
                    "n_false_positive_questions": int(fp["question_id"].nunique()),
                    "mean_false_positive": float(left.mean()) if len(left) else None,
                    "mean_true_positive": float(right.mean()) if len(right) else None,
                    "median_false_positive": float(left.median()) if len(left) else None,
                    "median_true_positive": float(right.median()) if len(right) else None,
                    "cohens_d_fp_minus_tp": d,
                    "abs_cohens_d": None if d is None else abs(d),
                }
            )
        fp_table = pd.DataFrame(fp_records).sort_values("abs_cohens_d", ascending=False)
        fp_table.to_csv(results_dir / "experiment4_jev_false_positive_analysis.csv", index=False)
        write_json(
            results_dir / "experiment4_jev_false_positive_summary.json",
            {
                "high_jev_threshold": high_jev,
                "train_high_jev_states": int(len(high)),
                "train_false_positive_states": int(len(fp)),
                "train_true_positive_states": int(len(tp)),
                "validation_high_jev_states": int((validation["jev_score"] >= high_jev).sum()),
                "validation_false_positive_states": int(
                    ((validation["jev_score"] >= high_jev) & (~validation["evidence_sufficient"])).sum()
                ),
            },
        )
    else:
        fp_table = pd.DataFrame()
        write_json(
            results_dir / "experiment4_jev_false_positive_summary.json",
            {
                "completed": False,
                "reason": "Cached JEV scores were missing for one or more development states.",
                "train_missing": int(train["jev_score"].isna().sum()),
                "validation_missing": int(validation["jev_score"].isna().sum()),
            },
        )

    complementarity_rows = []
    group_results = []
    diagnostic_payload = {"jev_available": jev_available, "models": []}
    if jev_available:
        train = train.copy()
        validation = validation.copy()
        train["jev_score"] = train["jev_score"].astype(float)
        validation["jev_score"] = validation["jev_score"].astype(float)

        model_specs = [
            ("jev_alone", ["jev_score"]),
            ("jev_plus_step", ["jev_score", "retrieval_step"]),
            ("jev_plus_existing_stream_b", ["jev_score"] + EXISTING_STREAM_B_FEATURES),
            ("jev_plus_entity", ["jev_score"] + GROUP_FEATURES["A_entity"]),
            ("jev_plus_semantic_novelty", ["jev_score"] + GROUP_FEATURES["B_semantic_novelty"]),
            ("jev_plus_redundancy", ["jev_score"] + GROUP_FEATURES["C_redundancy"]),
            ("jev_plus_bm25", ["jev_score"] + GROUP_FEATURES["D_bm25"]),
            ("jev_plus_multihop", ["jev_score"] + GROUP_FEATURES["E_multihop"]),
            ("jev_plus_step_volume", ["jev_score"] + GROUP_FEATURES["F_step_volume"]),
        ]
        fitted = {}
        for name, features in model_specs:
            result = fit_diagnostic(train, validation, features, max_iter=max_iter)
            replay = None
            if not result.get("skipped"):
                replay = sequential_replay(validation, result["validation_probabilities"])
            payload = {
                "name": name,
                "feature_names": features,
                "usable_feature_names": result.get("usable_feature_names"),
                "skipped": result.get("skipped", False),
                "train": result.get("train"),
                "validation": result.get("validation") or {},
                "validation_replay": replay,
                "coefficients": result.get("coefficients"),
            }
            group_results.append(payload)
            fitted[name] = result
            diagnostic_payload["models"].append(
                {k: v for k, v in payload.items() if k != "validation_probabilities"}
            )

        baseline = fitted["jev_plus_step"]
        baseline_auc = (baseline.get("validation") or {}).get("roc_auc") or 0.0
        for feature in STREAM_B_FULL_FEATURE_NAMES:
            if feature == "retrieval_step":
                continue
            independent = fit_diagnostic(train, validation, [feature], max_iter=max_iter)
            with_jev = fit_diagnostic(train, validation, ["jev_score", feature], max_iter=max_iter)
            with_jev_step = fit_diagnostic(
                train, validation, ["jev_score", "retrieval_step", feature], max_iter=max_iter
            )
            complementarity_rows.append(
                {
                    "feature": feature,
                    "group": FEATURE_GROUPS[feature],
                    "independent_validation_auc": (independent.get("validation") or {}).get("roc_auc"),
                    "jev_plus_feature_validation_auc": (with_jev.get("validation") or {}).get("roc_auc"),
                    "jev_step_feature_validation_auc": (with_jev_step.get("validation") or {}).get("roc_auc"),
                    "validation_auc_gain_over_jev_step": (
                        ((with_jev_step.get("validation") or {}).get("roc_auc") or 0.0) - baseline_auc
                    ),
                    "jev_step_feature_premature_stop_rate": (
                        (with_jev_step.get("validation") or {}).get("premature_stop_rate_among_insufficient")
                    ),
                    "jev_step_feature_insufficient_recall": (
                        (with_jev_step.get("validation") or {}).get("continue_recall_insufficient")
                    ),
                }
            )
        complementarity = pd.DataFrame(complementarity_rows).sort_values(
            "validation_auc_gain_over_jev_step", ascending=False
        )
        complementarity.to_csv(results_dir / "experiment5_complementarity.csv", index=False)
        print("completed experiments 4-6 diagnostic models", flush=True)
    else:
        complementarity = pd.DataFrame(
            columns=["feature", "validation_auc_gain_over_jev_step"]
        )
        write_json(
            results_dir / "experiment5_complementarity_unavailable.json",
            {"reason": "JEV scores unavailable; complementarity models were not fitted."},
        )

    condition_table = condition_feature_table(pd.concat([train, validation], ignore_index=True))
    condition_table.to_csv(results_dir / "experiment6_condition_behaviour.csv", index=False)
    paired = paired_condition_deltas(
        validation,
        [
            "question_entity_coverage",
            "unresolved_question_entity_ratio",
            "tfidf_novelty_mean",
            "n_unique_titles",
            "sentence_bridge_count",
            "bm25_max",
            "bm25_max_ratio_to_first",
            "cross_document_entity_ratio",
        ],
    )
    paired.to_csv(results_dir / "experiment6_paired_condition_deltas.csv", index=False)

    latency = measure_latency(cfg)
    write_json(results_dir / "experiment7_computational_feasibility.json", latency)
    print("completed experiment 7", flush=True)

    selection = select_features(
        dist_train, grouped, fp_table, group_results, complementarity, latency
    )

    if jev_available and selection["selected_features"]:
        selected = selection["selected_features"]
        extra_specs = [
            ("jev_plus_selected", ["jev_score"] + selected),
            ("jev_step_plus_selected", ["jev_score", "retrieval_step"] + selected),
        ]
        for name, features in extra_specs:
            result = fit_diagnostic(train, validation, features, max_iter=max_iter)
            replay = sequential_replay(validation, result["validation_probabilities"])
            payload = {
                "name": name,
                "feature_names": features,
                "usable_feature_names": result.get("usable_feature_names"),
                "skipped": result.get("skipped", False),
                "train": result.get("train"),
                "validation": result.get("validation") or {},
                "validation_replay": replay,
                "coefficients": result.get("coefficients"),
            }
            group_results.append(payload)
            diagnostic_payload["models"].append(payload)

    pd.DataFrame(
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
            for row in group_results
        ]
    ).to_csv(results_dir / "phase6_feature_group_comparisons.csv", index=False)
    write_json(results_dir / "phase6_diagnostic_models.json", json_safe(diagnostic_payload))
    write_json(results_dir / "phase7_feature_selection.json", json_safe(selection))

    plots = save_plots(
        plots_dir,
        train,
        validation,
        pearson,
        [row for row in group_results if row.get("validation")],
        fp_table,
        latency,
        selection["selected_features"],
    )

    summary = {
        "n_train_questions": int(train["question_id"].nunique()),
        "n_validation_questions": int(validation["question_id"].nunique()),
        "n_train_states": int(len(train)),
        "n_validation_states": int(len(validation)),
        "n_candidate_features": len(STREAM_B_FULL_FEATURE_NAMES),
        "jev_available": jev_available,
        "selected_features": selection["selected_features"],
        "plots": plots,
        "sealed_fresh_test_loaded": False,
        "final_controller_trained": False,
        "jev_thresholds_changed": False,
    }
    write_json(results_dir / "feasibility_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
