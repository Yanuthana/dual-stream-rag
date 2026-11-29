"""diagnose_poc.py — Read-only diagnostic analysis of the dual-stream PoC.

This script does not modify trained controllers, metrics, or trajectories.
It writes a JSON report under outputs/diagnostics/.

Usage:
    python scripts/diagnose_poc.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines import HeuristicBaseline, SemanticOnlyBaseline
from src.data_loader import get_context_map, load_gold_json, load_splits
from src.evaluate import collect_results, compute_metrics
from src.stopping_controller import DualStreamController
from src.train import build_dataset, select_threshold, train_classifier
from src.trajectory_features import FEATURE_NAMES, build_feature_vector
from src.trajectory_generator import load_trajectories


ROOT = Path(__file__).parent.parent
CONDITIONS = ["normal", "distractor", "ranking_degraded"]


def _round(x, n=4):
    if x is None:
        return None
    return round(float(x), n)


def _dist(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": _round(arr.mean()),
        "median": _round(np.median(arr)),
        "std": _round(arr.std()),
        "min": _round(arr.min()),
        "p25": _round(np.percentile(arr, 25)),
        "p75": _round(np.percentile(arr, 75)),
        "max": _round(arr.max()),
    }


def load_condition(condition: str) -> list[dict]:
    path = ROOT / "outputs" / "trajectories" / condition / "trajectories_enriched.jsonl"
    return load_trajectories(path)


def steps_for(trajectories: list[dict], ids: set[str]) -> list[dict]:
    rows = []
    for traj in trajectories:
        if traj["question_id"] not in ids:
            continue
        for sd in traj["steps"]:
            row = dict(sd)
            row["question_id"] = traj["question_id"]
            row["question"] = traj["question"]
            rows.append(row)
    return rows


def audit_splits(splits: dict[str, list[str]], trajectories: dict[str, list[dict]]) -> dict:
    sets = {name: set(ids) for name, ids in splits.items()}
    overlaps = {
        "train_val": sorted(sets["train"] & sets["val"]),
        "train_test": sorted(sets["train"] & sets["test"]),
        "val_test": sorted(sets["val"] & sets["test"]),
    }
    id_sets = {
        cond: {t["question_id"] for t in trajs}
        for cond, trajs in trajectories.items()
    }
    same_questions = all(id_sets[c] == id_sets["normal"] for c in CONDITIONS)
    return {
        "sizes": {name: len(ids) for name, ids in splits.items()},
        "overlaps": {k: v for k, v in overlaps.items()},
        "overlap_counts": {k: len(v) for k, v in overlaps.items()},
        "union_size": len(sets["train"] | sets["val"] | sets["test"]),
        "conditions_have_identical_question_ids": same_questions,
        "questions_per_condition": {c: len(s) for c, s in id_sets.items()},
        "test_ids_missing_from_normal": sorted(sets["test"] - id_sets["normal"]),
    }


def audit_labels(trajectories: list[dict], records_by_id: dict) -> dict:
    """Check sentence matching, monotonic coverage, and doc-id agreement."""
    non_monotonic = []
    short_steps = []
    substring_without_doc = []
    doc_without_substring = []
    evidence_over_truncation = 0
    n_steps = 0
    n_facts_checked = 0
    sufficient_then_lost = 0

    for traj in trajectories:
        rec = records_by_id[traj["question_id"]]
        context = get_context_map(rec)
        prev_cov = -1.0
        prev_sufficient = False
        if len(traj["steps"]) < 6:
            short_steps.append(
                {"question_id": traj["question_id"], "n_steps": len(traj["steps"])}
            )
        for sd in traj["steps"]:
            n_steps += 1
            if len(sd["accumulated_evidence"]) > 2048:
                evidence_over_truncation += 1
            cov = sd["label"]["coverage_fraction"]
            sufficient = sd["label"]["evidence_sufficient"]
            if cov + 1e-9 < prev_cov or (prev_sufficient and not sufficient):
                sufficient_then_lost += 1
                non_monotonic.append(
                    {
                        "question_id": traj["question_id"],
                        "step": sd["step"],
                        "coverage": cov,
                        "prev_coverage": prev_cov,
                    }
                )
            prev_cov = cov
            prev_sufficient = sufficient

            accumulated_ids = set(sd["accumulated_doc_ids"])
            norm_ev = " ".join(sd["accumulated_evidence"].split())
            for title, sent_idx in rec["supporting_facts"]:
                n_facts_checked += 1
                sentences = context.get(title, [])
                if sent_idx >= len(sentences):
                    continue
                sent = " ".join(sentences[sent_idx].split())
                doc_id = f"{title}|||{sent_idx}"
                in_text = bool(sent) and sent in norm_ev
                in_ids = doc_id in accumulated_ids
                if in_text and not in_ids:
                    substring_without_doc.append(
                        {
                            "question_id": traj["question_id"],
                            "step": sd["step"],
                            "title": title,
                            "sent_idx": sent_idx,
                            "sentence_chars": len(sent),
                        }
                    )
                if in_ids and not in_text:
                    doc_without_substring.append(
                        {
                            "question_id": traj["question_id"],
                            "step": sd["step"],
                            "title": title,
                            "sent_idx": sent_idx,
                        }
                    )

    return {
        "n_steps": n_steps,
        "trajectories_shorter_than_6": short_steps,
        "coverage_decreased_or_sufficiency_lost": sufficient_then_lost,
        "non_monotonic_examples": non_monotonic[:8],
        "supporting_fact_checks": n_facts_checked,
        "substring_match_without_annotated_doc_id": {
            "n": len(substring_without_doc),
            "examples": substring_without_doc[:8],
        },
        "annotated_doc_id_present_but_text_not_found": {
            "n": len(doc_without_substring),
            "examples": doc_without_substring[:8],
        },
        "steps_with_evidence_over_2048_chars": evidence_over_truncation,
        "fraction_steps_truncated_for_stream_a": _round(
            evidence_over_truncation / n_steps if n_steps else 0
        ),
    }


def audit_cache(trajectories: dict[str, list[dict]]) -> dict:
    per_condition = {}
    score_maps = {}
    evidence_maps = {}
    for cond, trajs in trajectories.items():
        cache_path = ROOT / "outputs" / "verifier_cache" / cond / "stream_a_cache.json"
        cache = {}
        if cache_path.exists():
            cache = json.loads(cache_path.read_text())
        mismatches = 0
        missing = 0
        scores = []
        smap = {}
        emap = {}
        for traj in trajs:
            for sd in traj["steps"]:
                key = f"{traj['question_id']}|||{sd['step']}"
                score = sd["stream_a"]["score"]
                scores.append(score)
                smap[key] = score
                emap[key] = sd["accumulated_evidence"]
                if key not in cache:
                    missing += 1
                elif abs(cache[key] - score) > 1e-9:
                    mismatches += 1
        score_maps[cond] = smap
        evidence_maps[cond] = emap
        per_condition[cond] = {
            "cache_path": str(cache_path.relative_to(ROOT)),
            "cache_entries": len(cache),
            "enriched_steps": len(smap),
            "cache_key_missing_for_enriched_step": missing,
            "cache_score_disagrees_with_enriched": mismatches,
            "score_distribution": _dist(scores),
            "unique_scores_rounded_3dp": len({round(s, 3) for s in scores}),
            "cache_key_includes_evidence_hash": False,
            "cache_key_format": "{question_id}|||{step}",
        }

    comparisons = {}
    base_scores = score_maps["normal"]
    base_ev = evidence_maps["normal"]
    for cond in ("distractor", "ranking_degraded"):
        both = set(base_scores) & set(score_maps[cond])
        ev_same_score_same = 0
        ev_same_score_diff = 0
        ev_diff_score_same = 0
        ev_diff_score_diff = 0
        for key in both:
            same_ev = base_ev[key] == evidence_maps[cond][key]
            same_sc = abs(base_scores[key] - score_maps[cond][key]) <= 1e-9
            if same_ev and same_sc:
                ev_same_score_same += 1
            elif same_ev and not same_sc:
                ev_same_score_diff += 1
            elif not same_ev and same_sc:
                ev_diff_score_same += 1
            else:
                ev_diff_score_diff += 1
        comparisons[f"normal_vs_{cond}"] = {
            "paired_steps": len(both),
            "same_evidence_same_score": ev_same_score_same,
            "same_evidence_different_score": ev_same_score_diff,
            "different_evidence_same_score": ev_diff_score_same,
            "different_evidence_different_score": ev_diff_score_diff,
        }

    stale = ROOT / "outputs" / "verifier_cache" / "stream_a_cache.json"
    stale_info = {"exists": stale.exists()}
    if stale.exists():
        stale_cache = json.loads(stale.read_text())
        vals = list(stale_cache.values())
        stale_info.update(
            {
                "entries": len(vals),
                "unique_rounded_3dp": len({round(v, 3) for v in vals}) if vals else 0,
                "min": _round(min(vals)) if vals else None,
                "max": _round(max(vals)) if vals else None,
                "used_by_current_train_script": False,
            }
        )

    return {"per_condition": per_condition, "cross_condition": comparisons, "stale_root_cache": stale_info}


def stream_a_split_report(rows: list[dict], threshold: float) -> dict:
    y = np.array([1 if r["label"]["evidence_sufficient"] else 0 for r in rows])
    s = np.array([r["stream_a"]["score"] for r in rows], dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]

    # Higher score => more likely sufficient. ROC/PR do not treat the score
    # as a calibrated probability.
    auc = float(roc_auc_score(y, s)) if len(set(y.tolist())) > 1 else None
    ap = float(average_precision_score(y, s)) if len(set(y.tolist())) > 1 else None
    baseline_ap = float(y.mean())

    pred = (s >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()
    # rows: true CONTINUE, true STOP; cols: pred CONTINUE, pred STOP

    by_step = []
    for step in range(6):
        mask = np.array([r["step"] == step for r in rows])
        if mask.sum() == 0:
            continue
        ys = y[mask]
        ss = s[mask]
        by_step.append(
            {
                "step": step,
                "n": int(mask.sum()),
                "sufficient_n": int(ys.sum()),
                "score_all": _dist(ss.tolist()),
                "score_insufficient": _dist(ss[ys == 0].tolist()),
                "score_sufficient": _dist(ss[ys == 1].tolist()),
            }
        )

    # Empirical sufficiency rate by score bin. This shows what would happen
    # if the cosine score were misread as P(sufficient).
    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    bin_rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (s >= lo) & (s < hi)
        if mask.sum() == 0:
            continue
        bin_rows.append(
            {
                "bin": f"[{lo:.1f}, {min(hi, 1.0):.1f})",
                "n": int(mask.sum()),
                "empirical_sufficiency_rate": _round(y[mask].mean()),
                "mean_score": _round(s[mask].mean()),
            }
        )

    # If the score were treated as a probability, these would be its
    # calibration errors. They are reported only to show that reading is wrong.
    ece, reliability = _ece(y, s, n_bins=10)
    return {
        "n_steps": int(len(y)),
        "n_sufficient": int(y.sum()),
        "n_insufficient": int((y == 0).sum()),
        "sufficient": _dist(pos.tolist()),
        "insufficient": _dist(neg.tolist()),
        "mean_gap_sufficient_minus_insufficient": _round(pos.mean() - neg.mean()) if len(pos) and len(neg) else None,
        "roc_auc": _round(auc),
        "average_precision": _round(ap),
        "positive_class_prevalence": _round(baseline_ap),
        "confusion_at_threshold": {
            "threshold": threshold,
            "labels": "rows [true CONTINUE, true STOP], cols [pred CONTINUE, pred STOP]",
            "matrix": cm,
            "predicted_stop_n": int(pred.sum()),
            "predicted_stop_rate": _round(pred.mean()),
        },
        "score_by_step": by_step,
        "empirical_sufficiency_by_score_bin": bin_rows,
        "if_misread_as_probability": {
            "warning": "Cosine scores are not probabilities. These numbers show the error of that reading.",
            "brier_score": _round(brier_score_loss(y, np.clip(s, 0, 1))),
            "expected_calibration_error_10bin": _round(ece),
            "reliability_bins": reliability,
        },
    }


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        conf = float(p[mask].mean())
        freq = float(y[mask].mean())
        total += (n / len(p)) * abs(freq - conf)
        rows.append(
            {
                "bin": f"[{lo:.1f}, {hi:.1f}]",
                "n": n,
                "mean_score": _round(conf),
                "empirical_positive_rate": _round(freq),
                "gap": _round(freq - conf),
            }
        )
    return total, rows


def first_stop_policy(clf, threshold: float, columns: list[int] | None = None):
    def policy(steps: list[dict]) -> dict:
        last = steps[-1]
        chosen = last
        decisions = []
        for sd in steps:
            full = build_feature_vector(sd["stream_a"]["score"], sd["stream_b"])
            fv = full if columns is None else [full[i] for i in columns]
            proba = clf.predict_proba(np.array([fv]))[0]
            stop_idx = list(clf.classes_).index(1)
            stop_p = float(proba[stop_idx])
            decision = "STOP" if stop_p >= threshold else "CONTINUE"
            decisions.append({"step": sd["step"], "decision": decision, "stop_probability": stop_p})
            if decision == "STOP":
                chosen = sd
                break
        return {
            "stopping_step": chosen["step"],
            "n_loops": chosen["step"] + 1,
            "stopped_early": chosen["step"] < last["step"],
            "stopping_evidence": chosen["accumulated_evidence"],
            "stopping_label": chosen.get("label", {}),
            "step_decisions": decisions,
        }

    return policy


def question_metrics(trajectories, ids, policy_fn, name) -> dict:
    results = collect_results(trajectories, ids, policy_fn, name)
    agg = compute_metrics(results)
    ran_to_end = sum(1 for r in results if not r["stopped_early"])
    insufficient_at_stop = sum(1 for r in results if not r["evidence_sufficient_at_stop"])
    return {
        "aggregate": agg,
        "stopped_at_final_step_n": ran_to_end,
        "insufficient_at_chosen_step_including_final_step_n": insufficient_at_stop,
        "insufficient_at_chosen_step_rate": _round(insufficient_at_stop / len(results) if results else 0),
        "per_question": results,
    }


def flatten_metrics(block: dict) -> dict:
    agg = block["aggregate"]
    return {
        "n_questions": agg["n_questions"],
        "premature_stop_n": agg["premature_stops"]["n"],
        "premature_stop_rate": agg["premature_stops"]["rate"],
        "premature_denominator": agg["premature_stops"]["denominator"],
        "successful_stop_n": agg["successful_stops"]["n"],
        "successful_stop_rate": agg["successful_stops"]["rate"],
        "avg_retrieval_loops": agg["avg_retrieval_loops"],
        "avg_coverage_at_stop": agg["avg_coverage_at_stop"],
        "avg_unnecessary_loops": agg["avg_unnecessary_loops"],
        "stopped_at_final_step_n": block["stopped_at_final_step_n"],
        "insufficient_including_final_step_rate": block["insufficient_at_chosen_step_rate"],
    }


def run_ablations(trajectories, splits) -> dict:
    groups = {
        "A_stream_a_only": ["stream_a_score"],
        "B_stream_a_plus_new_entity": ["stream_a_score", "new_entity_count", "new_entity_ratio"],
        "C_stream_a_plus_doc_overlap": ["stream_a_score", "doc_overlap_ratio", "new_doc_count"],
        "D_stream_a_plus_score_margin": ["stream_a_score", "score_margin"],
        "E_stream_a_plus_all_trajectory": list(FEATURE_NAMES),
    }
    normal = trajectories["normal"]
    train_ids = set(splits["train"])
    val_ids = set(splits["val"])
    test_ids = set(splits["test"])
    X_train, y_train, _ = build_dataset(normal, train_ids)
    X_val, y_val, _ = build_dataset(normal, val_ids)

    saved = DualStreamController.load(
        ROOT / "outputs" / "models" / "controller_normal_logistic_regression.json"
    )
    saved_eval = {}
    for cond, trajs in trajectories.items():
        block = question_metrics(trajs, test_ids, saved.predict_trajectory, "saved_dual_stream")
        saved_eval[cond] = flatten_metrics(block)

    results = {"saved_controller_recomputed": saved_eval, "ablations": {}}
    for name, feats in groups.items():
        cols = [FEATURE_NAMES.index(f) for f in feats]
        clf = train_classifier(
            X_train[:, cols],
            y_train,
            model_type="logistic_regression",
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        threshold, sweep = select_threshold(clf, X_val[:, cols], y_val)
        coefs = {
            feats[i]: _round(clf.coef_[0][i], 4)
            for i in range(len(feats))
        }
        cond_metrics = {}
        for cond, trajs in trajectories.items():
            policy = first_stop_policy(clf, threshold, cols)
            block = question_metrics(trajs, test_ids, policy, name)
            cond_metrics[cond] = flatten_metrics(block)
        results["ablations"][name] = {
            "features": feats,
            "threshold_selected_on_validation_stop_f1": threshold,
            "validation_stop_f1": _round(sweep["best_f1_stop"]),
            "coefficients": coefs,
            "intercept": _round(clf.intercept_[0]),
            "test_metrics": cond_metrics,
        }
    return results


def threshold_sensitivity(trajectories, splits, controller: DualStreamController) -> dict:
    """Question-level trade-off on the normal validation split only."""
    val_ids = set(splits["val"])
    normal = trajectories["normal"]
    X_val, y_val, _ = build_dataset(normal, val_ids)
    thresholds = [i / 20 for i in range(1, 20)]
    rows = []
    for t in thresholds:
        policy = first_stop_policy(controller.classifier, t, None)
        block = question_metrics(normal, val_ids, policy, "dual_stream")
        flat = flatten_metrics(block)
        proba = controller.classifier.predict_proba(X_val)[:, list(controller.classifier.classes_).index(1)]
        pred = (proba >= t).astype(int)
        flat["validation_step_level_stop_f1"] = _round(f1_score(y_val, pred, pos_label=1, zero_division=0))
        flat["threshold"] = t
        flat["is_published_threshold"] = abs(t - controller.threshold) < 1e-9
        rows.append(flat)
    return {
        "split": "validation",
        "condition": "normal",
        "n_questions": len(val_ids),
        "published_threshold": controller.threshold,
        "selection_rule": "Published threshold maximises step-level STOP F1, not question-level premature-stop rate.",
        "rows": rows,
    }


def classifier_calibration(trajectories, splits, controller: DualStreamController) -> dict:
    out = {}
    for split_name in ("val", "test"):
        ids = set(splits[split_name])
        X, y, _ = build_dataset(trajectories["normal"], ids)
        proba = controller.classifier.predict_proba(X)[:, list(controller.classifier.classes_).index(1)]
        ece, bins = _ece(y, proba, n_bins=10)
        pred = (proba >= controller.threshold).astype(int)
        cm = confusion_matrix(y, pred, labels=[0, 1]).tolist()
        out[split_name] = {
            "n_steps": int(len(y)),
            "threshold": controller.threshold,
            "roc_auc": _round(roc_auc_score(y, proba)),
            "average_precision": _round(average_precision_score(y, proba)),
            "brier_score": _round(brier_score_loss(y, proba)),
            "expected_calibration_error_10bin": _round(ece),
            "reliability_bins": bins,
            "confusion_matrix": {
                "labels": "rows [true CONTINUE, true STOP], cols [pred CONTINUE, pred STOP]",
                "matrix": cm,
            },
        }
    # Standardised coefficients from the saved model, using training-set scale.
    X_train, y_train, _ = build_dataset(trajectories["normal"], set(splits["train"]))
    coef = controller.classifier.coef_[0]
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    out["saved_model_coefficients"] = {
        "threshold": controller.threshold,
        "intercept": _round(controller.classifier.intercept_[0]),
        "features": [
            {
                "name": name,
                "coefficient": _round(coef[i]),
                "train_std": _round(std[i]),
                "coef_times_train_std": _round(coef[i] * std[i]),
            }
            for i, name in enumerate(FEATURE_NAMES)
        ],
    }
    return out


def _supporting_text(record: dict, title: str, sent_idx: int) -> str:
    context = get_context_map(record)
    sentences = context.get(title, [])
    if sent_idx >= len(sentences):
        return "<annotation index out of range>"
    return sentences[sent_idx]


def failure_analysis(trajectories, splits, records_by_id, controller: DualStreamController) -> dict:
    test_ids = set(splits["test"])
    normal = [t for t in trajectories["normal"] if t["question_id"] in test_ids]
    sem = SemanticOnlyBaseline()
    flat_val = steps_for(
        [t for t in trajectories["normal"] if t["question_id"] in set(splits["val"])],
        set(splits["val"]),
    )
    sem_threshold = sem.sweep_threshold(flat_val)
    heur = HeuristicBaseline()
    heur_overlap, heur_sem = heur.sweep_thresholds(flat_val)

    dual_by_q = {}
    sem_by_q = {}
    cases = []
    for traj in normal:
        dual = controller.predict_trajectory(traj["steps"])
        semantic = sem.predict(traj["steps"])
        dual_by_q[traj["question_id"]] = dual
        sem_by_q[traj["question_id"]] = semantic
        label = dual["stopping_label"]
        premature = dual["stopped_early"] and not label.get("evidence_sufficient", False)
        if not premature:
            continue
        stop_step = dual["stopping_step"]
        step_dict = next(sd for sd in traj["steps"] if sd["step"] == stop_step)
        decision = dual["step_decisions"][-1]
        record = records_by_id[traj["question_id"]]
        missing = []
        for title, sent_idx in label.get("missing_facts", []):
            missing.append(
                {
                    "title": title,
                    "sent_idx": sent_idx,
                    "text": _supporting_text(record, title, sent_idx),
                }
            )
        covered = []
        for title, sent_idx in label.get("covered_facts", []):
            covered.append(
                {
                    "title": title,
                    "sent_idx": sent_idx,
                    "text": _supporting_text(record, title, sent_idx),
                }
            )
        later = []
        for sd in traj["steps"]:
            if sd["step"] <= stop_step:
                continue
            later.append(
                {
                    "step": sd["step"],
                    "coverage_fraction": sd["label"]["coverage_fraction"],
                    "evidence_sufficient": sd["label"]["evidence_sufficient"],
                    "stream_a_score": _round(sd["stream_a"]["score"]),
                }
            )
        eventually = next((x for x in later if x["evidence_sufficient"]), None)
        retrieved_so_far = []
        for sd in traj["steps"]:
            if sd["step"] > stop_step:
                break
            retrieved_so_far.append(
                {
                    "step": sd["step"],
                    "query": sd["query"],
                    "doc_ids": sd["retrieved_doc_ids"],
                    "texts": sd["retrieved_texts"],
                    "stream_a_score": _round(sd["stream_a"]["score"]),
                }
            )
        cases.append(
            {
                "question_id": traj["question_id"],
                "question": traj["question"],
                "answer_not_used_as_a_feature": record.get("answer"),
                "stopping_step": stop_step,
                "n_loops": dual["n_loops"],
                "coverage_at_stop": label.get("coverage_fraction"),
                "stream_a_score": step_dict["stream_a"]["score"],
                "stream_a_mode": step_dict["stream_a"]["mode"],
                "stream_b": {
                    k: step_dict["stream_b"][k]
                    for k in (
                        "new_entity_count",
                        "new_entity_ratio",
                        "doc_overlap_ratio",
                        "new_doc_count",
                        "score_margin",
                        "saturation_flag",
                        "step",
                    )
                },
                "stop_probability": decision["stop_probability"],
                "threshold": controller.threshold,
                "decision": decision["decision"],
                "covered_facts": covered,
                "missing_facts": missing,
                "retrieved_so_far": retrieved_so_far,
                "later_steps_in_saved_trajectory": later,
                "evidence_eventually_sufficient_within_budget": eventually is not None,
                "first_later_sufficient_step": None if eventually is None else eventually["step"],
                "semantic_only_stopping_step": semantic["stopping_step"],
                "semantic_only_sufficient": semantic["stopping_label"].get("evidence_sufficient", False),
            }
        )

    better = []
    for traj in normal:
        qid = traj["question_id"]
        dual = dual_by_q[qid]
        semantic = sem_by_q[qid]
        sem_premature = semantic["stopped_early"] and not semantic["stopping_label"].get("evidence_sufficient", False)
        dual_premature = dual["stopped_early"] and not dual["stopping_label"].get("evidence_sufficient", False)
        dual_success = dual["stopped_early"] and dual["stopping_label"].get("evidence_sufficient", False)
        if sem_premature and not dual_premature:
            better.append(
                {
                    "question_id": qid,
                    "question": traj["question"],
                    "semantic_only_step": semantic["stopping_step"],
                    "semantic_only_coverage": semantic["stopping_label"].get("coverage_fraction"),
                    "semantic_only_score": next(
                        sd["stream_a"]["score"] for sd in traj["steps"] if sd["step"] == semantic["stopping_step"]
                    ),
                    "dual_step": dual["stopping_step"],
                    "dual_coverage": dual["stopping_label"].get("coverage_fraction"),
                    "dual_sufficient": dual["stopping_label"].get("evidence_sufficient", False),
                    "dual_success_early_stop": dual_success,
                    "dual_stop_probability": dual["step_decisions"][-1]["stop_probability"],
                    "why_dual_waited": _why_waited(traj, semantic["stopping_step"], dual["stopping_step"]),
                }
            )

    return {
        "semantic_only_threshold_selected_on_normal_validation": sem_threshold,
        "heuristic_thresholds_selected_on_normal_validation": {
            "overlap_min": heur_overlap,
            "min_semantic": heur_sem,
        },
        "normal_test_premature_cases": cases,
        "normal_test_dual_better_than_semantic_only": better,
        "counts": {
            "test_questions": len(normal),
            "dual_premature": len(cases),
            "dual_premature_but_later_step_becomes_sufficient": sum(
                1 for c in cases if c["evidence_eventually_sufficient_within_budget"]
            ),
            "dual_premature_and_never_sufficient_within_budget": sum(
                1 for c in cases if not c["evidence_eventually_sufficient_within_budget"]
            ),
            "semantic_premature_and_dual_not": len(better),
        },
    }


def _why_waited(traj: dict, semantic_step: int, dual_step: int) -> list[dict]:
    rows = []
    for sd in traj["steps"]:
        if sd["step"] > dual_step:
            break
        rows.append(
            {
                "step": sd["step"],
                "stream_a_score": _round(sd["stream_a"]["score"]),
                "new_entity_count": sd["stream_b"]["new_entity_count"],
                "doc_overlap_ratio": sd["stream_b"]["doc_overlap_ratio"],
                "saturation_flag": sd["stream_b"]["saturation_flag"],
                "evidence_sufficient": sd["label"]["evidence_sufficient"],
                "semantic_only_would_have_stopped_here": sd["step"] == semantic_step,
            }
        )
    return rows


def stream_a_policy_behaviour(trajectories, splits, sem_threshold: float) -> dict:
    """Explain why a raw score threshold stops at loop 1."""
    out = {}
    for split_name in ("val", "test"):
        ids = set(splits[split_name])
        rows = steps_for(trajectories["normal"], ids)
        by_q: dict[str, list] = {}
        for r in rows:
            by_q.setdefault(r["question_id"], []).append(r)
        step0_is_max = 0
        step0_above = 0
        score_decreases_after_0 = 0
        n = 0
        for steps in by_q.values():
            steps = sorted(steps, key=lambda s: s["step"])
            n += 1
            scores = [s["stream_a"]["score"] for s in steps]
            if scores[0] >= max(scores):
                step0_is_max += 1
            if scores[0] >= sem_threshold:
                step0_above += 1
            if len(scores) > 1 and scores[1] < scores[0]:
                score_decreases_after_0 += 1
        out[split_name] = {
            "n_questions": n,
            "semantic_threshold": sem_threshold,
            "step0_score_is_max_in_trajectory": step0_is_max,
            "step0_score_meets_semantic_threshold": step0_above,
            "score_drops_from_step0_to_step1": score_decreases_after_0,
        }
    return out


def main() -> None:
    splits = load_splits(ROOT / "data" / "splits.json")
    with (ROOT / "config.yaml").open(encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    records = load_gold_json(ROOT / cfg["data"]["gold_json"])
    records_by_id = {r["_id"]: r for r in records}
    trajectories = {cond: load_condition(cond) for cond in CONDITIONS}
    controller = DualStreamController.load(
        ROOT / "outputs" / "models" / "controller_normal_logistic_regression.json"
    )

    # Semantic threshold is needed by the Stream A confusion matrix. Select it
    # from validation only, matching run_experiments.py.
    sem = SemanticOnlyBaseline()
    flat_val = steps_for(trajectories["normal"], set(splits["val"]))
    sem_threshold = sem.sweep_threshold(flat_val)

    stream_a = {}
    for split_name in ("train", "val", "test"):
        rows = steps_for(trajectories["normal"], set(splits[split_name]))
        stream_a[split_name] = stream_a_split_report(rows, sem_threshold)
    # Distractor test, same questions, different evidence.
    stream_a["test_distractor"] = stream_a_split_report(
        steps_for(trajectories["distractor"], set(splits["test"])),
        sem_threshold,
    )

    # Silence training prints somewhat by leaving them; they document the rerun.
    print("\n=== AUDIT ===")
    audit = {
        "splits": audit_splits(splits, trajectories),
        "labels_normal": audit_labels(trajectories["normal"], records_by_id),
        "cache": audit_cache(trajectories),
        "published_dual_stream_threshold": controller.threshold,
        "semantic_only_threshold_from_normal_validation": sem_threshold,
    }
    print("\n=== STREAM A / ABLATION / THRESHOLDS / FAILURES ===")
    ablation = run_ablations(trajectories, splits)
    sensitivity = threshold_sensitivity(trajectories, splits, controller)
    calibration = classifier_calibration(trajectories, splits, controller)
    failures = failure_analysis(trajectories, splits, records_by_id, controller)
    behaviour = stream_a_policy_behaviour(trajectories, splits, sem_threshold)

    payload = {
        "audit": audit,
        "stream_a_normal": stream_a,
        "stream_a_policy_behaviour": behaviour,
        "classifier_diagnostics": calibration,
        "ablation": ablation,
        "threshold_sensitivity_validation_only": sensitivity,
        "failure_analysis": {
            "semantic_only_threshold_selected_on_normal_validation": failures[
                "semantic_only_threshold_selected_on_normal_validation"
            ],
            "heuristic_thresholds_selected_on_normal_validation": failures[
                "heuristic_thresholds_selected_on_normal_validation"
            ],
            "counts": failures["counts"],
            "normal_test_premature_cases": failures["normal_test_premature_cases"],
            "normal_test_dual_better_than_semantic_only": failures[
                "normal_test_dual_better_than_semantic_only"
            ],
        },
    }

    out_dir = ROOT / "outputs" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "diagnostic_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
