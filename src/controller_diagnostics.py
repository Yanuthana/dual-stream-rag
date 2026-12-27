"""Offline diagnosis of premature stopping decisions.

Gold supporting-fact coverage and later trajectory states may be used here
for analysis only. They are never exposed as runtime controller inputs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.controller_dataset import trajectory_records
from src.controller_eval import (
    OUTCOME_PREMATURE,
    aggregate_trajectory_metrics,
    evaluate_by_condition,
    replay_one_trajectory,
)
from src.controller_features import SELECTED_STREAM_B_FEATURES
from src.development_trajectories import load_jsonl, resolve_path


CATEGORY_RECOVERABLE = "recoverable_premature_stop"
CATEGORY_UNRECOVERABLE = "unrecoverable_within_budget_premature_stop"


def classify_premature_stop(replay: dict[str, Any]) -> str | None:
    if not replay.get("premature_stop"):
        return None
    if replay.get("never_sufficient"):
        return CATEGORY_UNRECOVERABLE
    first = replay.get("first_sufficient_step")
    stopping = replay.get("stopping_step")
    if first is not None and stopping is not None and int(first) > int(stopping):
        return CATEGORY_RECOVERABLE
    if first is not None:
        return CATEGORY_RECOVERABLE
    return CATEGORY_UNRECOVERABLE


def enrich_replay_row(replay: dict[str, Any]) -> dict[str, Any]:
    row = dict(replay)
    category = classify_premature_stop(row)
    row["premature_category"] = category
    row["recoverable_premature_stop"] = category == CATEGORY_RECOVERABLE
    row["unrecoverable_premature_stop"] = category == CATEGORY_UNRECOVERABLE
    row["insufficient_evidence_termination"] = not bool(row.get("evidence_sufficient_at_stop"))
    return row


def enrich_replay(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [enrich_replay_row(row) for row in results]


def replay_decision_sequence(
    steps: list[dict[str, Any]],
    decisions: list[str],
    max_loops: int,
    scores: list[float] | None = None,
) -> dict[str, Any]:
    if len(steps) != len(decisions):
        raise ValueError("Each retrieval state must have one STOP/CONTINUE decision.")
    probabilities = []
    for index, decision in enumerate(decisions):
        if decision not in {"STOP", "CONTINUE"}:
            raise ValueError(f"Invalid decision {decision}")
        if scores is None:
            probabilities.append(1.0 if decision == "STOP" else 0.0)
        else:
            probabilities.append(float(scores[index]))
    stop_index = None
    for index, decision in enumerate(decisions):
        if decision == "STOP":
            stop_index = index
            break
    forced_probs = [1.0 if decision == "STOP" else 0.0 for decision in decisions]
    replay = replay_one_trajectory(steps, forced_probs, 0.5, max_loops)
    if scores is not None:
        chosen = stop_index if stop_index is not None else len(steps) - 1
        replay["stop_probability_at_termination"] = float(scores[chosen])
        replay["decision_score_is_probability"] = False
    return enrich_replay_row(replay)


def trajectory_step_payloads(frame: pd.DataFrame) -> list[dict[str, Any]]:
    work = frame.reset_index(drop=True)
    records = trajectory_records(work)
    payloads = []
    offset_lookup = {index: position for position, index in enumerate(work.index)}
    for record in records:
        positions = [offset_lookup[index] for index in record["indices"]]
        rows = [work.iloc[position] for position in positions]
        payloads.append(
            {
                "question_id": record["question_id"],
                "condition": record["condition"],
                "record": record,
                "rows": rows,
                "positions": positions,
            }
        )
    return payloads


def replay_with_policy(
    frame: pd.DataFrame,
    policy,
    max_loops: int,
) -> list[dict[str, Any]]:
    results = []
    for payload in trajectory_step_payloads(frame):
        history: list[dict[str, Any]] = []
        decisions = []
        scores = []
        steps = []
        for row in payload["rows"]:
            state = runtime_state_from_row(row, max_loops=max_loops, history=history)
            outcome = policy(state, history)
            decision = outcome["decision"]
            decisions.append(decision)
            scores.append(float(outcome.get("decision_score", 0.0)))
            steps.append(
                {
                    "step": int(row["step"]),
                    "evidence_sufficient": bool(row["evidence_sufficient"]),
                    "coverage_ratio": float(row["coverage_ratio"]),
                }
            )
            history.append(
                {
                    "step": int(row["step"]),
                    "jev_score": float(row["jev_score"]),
                    "decision": decision,
                    "stream_b": {
                        name: float(row[name])
                        for name in SELECTED_STREAM_B_FEATURES
                        if name in row and pd.notna(row[name])
                    },
                }
            )
        replay = replay_decision_sequence(steps, decisions, max_loops, scores=scores)
        replay["question_id"] = payload["question_id"]
        replay["condition"] = payload["condition"]
        replay["n_available_steps"] = payload["record"]["n_steps"]
        results.append(replay)
    return results


def runtime_state_from_row(
    row: pd.Series | dict[str, Any],
    *,
    max_loops: int,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    data = dict(row) if not isinstance(row, dict) else row
    stream_b = {}
    for name in SELECTED_STREAM_B_FEATURES:
        if name in data and data[name] is not None:
            stream_b[name] = float(data[name])
    step = int(data["step"] if "step" in data else data["retrieval_step"])
    return {
        "question": data.get("question"),
        "jev_score": float(data["jev_score"]),
        "retrieval_step": step,
        "stream_b_features": stream_b,
        "max_retrieval_budget": int(max_loops),
        "remaining_budget": max(0, int(max_loops) - (step + 1)),
        "history": list(history or []),
    }


def summarise_enriched(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = evaluate_by_condition(results)
    summary["aggregate"] = _add_recovery_metrics(results, summary["aggregate"])
    by_condition = {}
    grouped = defaultdict(list)
    for row in results:
        grouped[row["condition"]].append(row)
    for condition, rows in grouped.items():
        by_condition[condition] = _add_recovery_metrics(
            rows, summary["by_condition"][condition]
        )
    summary["by_condition"] = by_condition
    if by_condition:
        worst = max(
            by_condition.items(),
            key=lambda item: item[1]["premature_stop_rate"],
        )
        summary["worst_condition"] = {
            "condition": worst[0],
            "premature_stop_rate": worst[1]["premature_stop_rate"],
            "recoverable_premature_stop_rate": worst[1]["recoverable_premature_stop_rate"],
            "evidence_sufficiency_at_termination": worst[1][
                "evidence_sufficiency_at_termination"
            ],
            "avg_retrieval_steps": worst[1]["avg_retrieval_steps"],
        }
    return summary


def _add_recovery_metrics(
    results: list[dict[str, Any]],
    base: dict[str, Any],
) -> dict[str, Any]:
    n = len(results) or 1
    n_recoverable = sum(1 for row in results if row.get("recoverable_premature_stop"))
    n_unrecoverable = sum(1 for row in results if row.get("unrecoverable_premature_stop"))
    n_insufficient_end = sum(
        1 for row in results if row.get("insufficient_evidence_termination")
    )
    n_issued = sum(1 for row in results if row.get("issued_stop"))
    payload = dict(base)
    payload["recoverable_premature_stop_rate"] = n_recoverable / n
    payload["recoverable_premature_stop_n"] = n_recoverable
    payload["unrecoverable_premature_stop_rate"] = n_unrecoverable / n
    payload["unrecoverable_premature_stop_n"] = n_unrecoverable
    payload["insufficient_evidence_termination_rate"] = n_insufficient_end / n
    payload["controller_stop_rate"] = n_issued / n
    payload["rarely_issues_stop"] = (
        payload.get("budget_exhaustion_rate", 0.0) >= 0.80
        or payload.get("avg_retrieval_steps", 0.0) >= 5.50
    )
    return payload


def load_missing_fact_lookup(cfg: dict[str, Any], split: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    lookup = {}
    for condition in cfg["conditions"]:
        path = resolve_path(cfg["trajectory_root"]) / split / condition / "labels.jsonl"
        for record in load_jsonl(path):
            for item in record["step_labels"]:
                lookup[(record["question_id"], condition, int(item["step"]))] = {
                    "missing_supporting_facts": int(item["missing_supporting_facts"]),
                    "required_supporting_facts": int(item["required_supporting_facts"]),
                    "retrieved_supporting_facts": int(item["retrieved_supporting_facts"]),
                    "coverage_ratio": float(item["coverage_ratio"]),
                }
    return lookup


def diagnose_controller(
    name: str,
    frame: pd.DataFrame,
    replay: list[dict[str, Any]],
    missing_lookup: dict[tuple[str, str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    enriched = enrich_replay(replay)
    work = frame.reset_index(drop=True)
    index = {
        (row.question_id, row.condition, int(row.step)): row
        for row in work.itertuples(index=False)
    }
    premature_rows = []
    for item in enriched:
        if not item["premature_stop"]:
            continue
        key = (item["question_id"], item["condition"], int(item["stopping_step"]))
        state = index[key]
        missing = None
        if missing_lookup is not None:
            missing = missing_lookup.get(key)
        premature_rows.append(
            {
                "question_id": item["question_id"],
                "condition": item["condition"],
                "stopping_step": int(item["stopping_step"]),
                "executed_steps": int(item["executed_steps"]),
                "jev_score": float(state.jev_score),
                "coverage_ratio": float(state.coverage_ratio),
                "missing_supporting_facts": None
                if missing is None
                else missing["missing_supporting_facts"],
                "required_supporting_facts": None
                if missing is None
                else missing["required_supporting_facts"],
                "first_sufficient_step": item["first_sufficient_step"],
                "never_sufficient": bool(item["never_sufficient"]),
                "category": item["premature_category"],
                "stream_b": {
                    feature: float(getattr(state, feature))
                    for feature in SELECTED_STREAM_B_FEATURES
                },
            }
        )

    by_step = Counter(row["stopping_step"] for row in premature_rows)
    by_condition = Counter(row["condition"] for row in premature_rows)
    by_category = Counter(row["category"] for row in premature_rows)
    high_jev = [row for row in premature_rows if row["jev_score"] >= 0.70]
    later_recoverable = [
        row for row in premature_rows if row["category"] == CATEGORY_RECOVERABLE
    ]
    return {
        "controller": name,
        "n_trajectories": len(enriched),
        "n_premature": len(premature_rows),
        "premature_stop_rate": len(premature_rows) / max(len(enriched), 1),
        "recoverable_n": by_category.get(CATEGORY_RECOVERABLE, 0),
        "unrecoverable_n": by_category.get(CATEGORY_UNRECOVERABLE, 0),
        "recoverable_rate": by_category.get(CATEGORY_RECOVERABLE, 0) / max(len(enriched), 1),
        "unrecoverable_rate": by_category.get(CATEGORY_UNRECOVERABLE, 0)
        / max(len(enriched), 1),
        "premature_by_step": {str(step): int(count) for step, count in sorted(by_step.items())},
        "premature_by_condition": dict(by_condition),
        "mean_jev_at_premature_stop": _mean([row["jev_score"] for row in premature_rows]),
        "mean_coverage_at_premature_stop": _mean(
            [row["coverage_ratio"] for row in premature_rows]
        ),
        "mean_missing_facts_at_premature_stop": _mean(
            [
                row["missing_supporting_facts"]
                for row in premature_rows
                if row["missing_supporting_facts"] is not None
            ]
        ),
        "high_jev_premature_n": len(high_jev),
        "high_jev_premature_share": len(high_jev) / max(len(premature_rows), 1),
        "recoverable_share_of_premature": len(later_recoverable) / max(len(premature_rows), 1),
        "mean_stream_b_at_premature_stop": {
            feature: _mean([row["stream_b"][feature] for row in premature_rows])
            for feature in SELECTED_STREAM_B_FEATURES
        },
        "cases": premature_rows,
        "summary": summarise_enriched(enriched),
    }


def high_confidence_analysis(
    frame: pd.DataFrame,
    *,
    high_jev_threshold: float = 0.70,
) -> dict[str, Any]:
    high = frame[frame["jev_score"] >= high_jev_threshold]
    sufficient = high[high["evidence_sufficient"]]
    insufficient = high[~high["evidence_sufficient"]]
    feature_auc = {}
    y = high["evidence_sufficient"].astype(int).to_numpy()
    for feature in ["jev_score", *SELECTED_STREAM_B_FEATURES]:
        values = high[feature].to_numpy(dtype=float)
        if len(np.unique(y)) < 2:
            feature_auc[feature] = None
            continue
        try:
            feature_auc[feature] = float(roc_auc_score(y, values))
        except ValueError:
            feature_auc[feature] = None
    bins = []
    edges = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (frame["jev_score"] >= left) & (frame["jev_score"] < right)
        subset = frame[mask]
        if subset.empty:
            continue
        bins.append(
            {
                "left": left,
                "right": right,
                "n": int(len(subset)),
                "sufficient_rate": float(subset["evidence_sufficient"].mean()),
                "insufficient_n": int((~subset["evidence_sufficient"]).sum()),
                "mean_coverage": float(subset["coverage_ratio"].mean()),
            }
        )
    return {
        "high_jev_threshold": high_jev_threshold,
        "n_high_jev_states": int(len(high)),
        "n_high_jev_sufficient": int(len(sufficient)),
        "n_high_jev_insufficient": int(len(insufficient)),
        "high_jev_insufficient_rate": float((~high["evidence_sufficient"]).mean())
        if len(high)
        else None,
        "sufficient_stream_b_means": {
            feature: float(sufficient[feature].mean()) if len(sufficient) else None
            for feature in SELECTED_STREAM_B_FEATURES
        },
        "insufficient_stream_b_means": {
            feature: float(insufficient[feature].mean()) if len(insufficient) else None
            for feature in SELECTED_STREAM_B_FEATURES
        },
        "high_jev_sufficiency_auc": feature_auc,
        "jev_confidence_bins": bins,
        "note": (
            "High JEV confidence is not treated as proof of supporting-fact "
            "sufficiency. Stream B AUCs measure whether progress features rank "
            "sufficient high-JEV states above incomplete high-JEV states."
        ),
    }


def training_feature_ranges(frame: pd.DataFrame) -> dict[str, Any]:
    sufficient = frame[frame["evidence_sufficient"]]
    insufficient = frame[~frame["evidence_sufficient"]]
    high_false = frame[(frame["jev_score"] >= 0.70) & (~frame["evidence_sufficient"])]
    ranges = {}
    for feature in ["jev_score", *SELECTED_STREAM_B_FEATURES, "retrieval_step"]:
        ranges[feature] = {
            "all_quantiles": _quantiles(frame[feature]),
            "sufficient_quantiles": _quantiles(sufficient[feature]),
            "insufficient_quantiles": _quantiles(insufficient[feature]),
            "high_jev_false_positive_quantiles": _quantiles(high_false[feature])
            if len(high_false)
            else {},
        }
    return {
        "n_states": int(len(frame)),
        "n_sufficient": int(len(sufficient)),
        "n_high_jev_false_positive": int(len(high_false)),
        "features": ranges,
        "directions": {
            "entity_accum_unique_count": "higher_in_sufficient_states",
            "n_unique_titles": "higher_in_sufficient_states",
            "question_keyword_coverage": "higher_in_sufficient_states",
            "bm25_mean_ratio_to_first": "diagnostic_only_not_sufficiency_proof",
        },
    }


def _quantiles(series: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {}
    qs = values.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    return {str(float(index)): float(value) for index, value in qs.items()}


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def fixed_k_replay(frame: pd.DataFrame, k: int, max_loops: int) -> list[dict[str, Any]]:
    results = []
    for payload in trajectory_step_payloads(frame):
        rows = payload["rows"]
        steps = [
            {
                "step": int(row["step"]),
                "evidence_sufficient": bool(row["evidence_sufficient"]),
                "coverage_ratio": float(row["coverage_ratio"]),
            }
            for row in rows
        ]
        decisions = []
        for row in rows:
            executed = int(row["step"]) + 1
            decisions.append("STOP" if executed >= k else "CONTINUE")
        # Fixed-k is an evaluation baseline, not a sufficiency STOP. Record the
        # forced termination separately from controller STOP.
        last_index = min(len(steps), k) - 1
        if last_index < 0:
            last_index = 0
        chosen = steps[last_index]
        first_sufficient = payload["record"]["first_sufficient_step"]
        never = payload["record"]["never_sufficient"]
        sufficient = bool(chosen["evidence_sufficient"])
        reached_budget = k >= max_loops or last_index == len(steps) - 1 and (
            len(steps) >= max_loops or int(steps[-1]["step"]) + 1 >= max_loops
        )
        replay = {
            "question_id": payload["question_id"],
            "condition": payload["condition"],
            "n_available_steps": payload["record"]["n_steps"],
            "stopping_step": int(chosen["step"]),
            "executed_steps": int(chosen["step"]) + 1,
            "issued_stop": False,
            "forced_fixed_budget": True,
            "evidence_sufficient_at_stop": sufficient,
            "coverage_at_stop": float(chosen["coverage_ratio"]),
            "first_sufficient_step": first_sufficient,
            "never_sufficient": never,
            "extra_steps": None
            if first_sufficient is None
            else max(0, int(chosen["step"]) - int(first_sufficient)),
            "missed_stopping_opportunity": first_sufficient is not None
            and int(chosen["step"]) > int(first_sufficient),
            "budget_exhausted": bool(k >= max_loops and reached_budget),
            "environment_exhausted": payload["record"]["n_steps"] < k
            and payload["record"]["n_steps"] < max_loops,
            "premature_stop": False,
            "correct_stop": False,
            "outcome": (
                "fixed_budget_sufficient" if sufficient else "fixed_budget_insufficient"
            ),
            "stop_probability_at_termination": None,
        }
        results.append(enrich_replay_row(replay))
    return results
