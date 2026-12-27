"""Evidence-collection metrics for the Step 7.2 retrospective review.

Gold supporting facts are used only after a stopping decision is simulated.
They are never exposed as runtime controller inputs. The sealed fresh-test
split is never opened.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from src.controller_dataset import trajectory_records
from src.controller_diagnostics import enrich_replay_row
from src.controller_eval import replay_one_trajectory
from src.controller_features import assert_development_split, assert_not_sealed_path
from src.development_trajectories import load_jsonl, resolve_path, sha256_file


RECALL_BINS = (
    ("0.00", 0.0, 0.0),
    ("(0.00, 0.50)", 0.0, 0.5),
    ("0.50", 0.5, 0.5),
    ("(0.50, 1.00)", 0.5, 1.0),
    ("1.00", 1.0, 1.0),
)


def load_step7_2_config(
    config_path: str | Path = "data/expanded/step7_2_evidence_first_config.yaml",
) -> dict[str, Any]:
    path = resolve_path(config_path)
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    return cfg


def load_evidence_lookup(cfg: dict[str, Any], split: str) -> dict[tuple[str, str, int], dict[str, Any]]:
    assert_development_split(split)
    lookup: dict[tuple[str, str, int], dict[str, Any]] = {}
    for condition in cfg["conditions"]:
        path = resolve_path(cfg["trajectory_root"]) / split / condition / "labels.jsonl"
        assert_not_sealed_path(path)
        for record in load_jsonl(path):
            if record.get("split") != split:
                raise RuntimeError(f"Label split mismatch in {path}: {record.get('split')}")
            for item in record["step_labels"]:
                required = int(item["required_supporting_facts"])
                retrieved = int(item["retrieved_supporting_facts"])
                missing = int(item["missing_supporting_facts"])
                coverage = float(item["coverage_ratio"])
                expected = 0.0 if required <= 0 else retrieved / required
                if abs(coverage - expected) > 1e-9:
                    raise RuntimeError(
                        f"coverage_ratio mismatch for {record['question_id']} "
                        f"{condition} step {item['step']}: {coverage} vs {expected}"
                    )
                if retrieved + missing != required:
                    raise RuntimeError(
                        f"Supporting-fact counts do not add up for {record['question_id']} "
                        f"{condition} step {item['step']}"
                    )
                lookup[(record["question_id"], condition, int(item["step"]))] = {
                    "required_supporting_facts": required,
                    "retrieved_supporting_facts": retrieved,
                    "missing_supporting_facts": missing,
                    "coverage_ratio": coverage,
                    "evidence_sufficient": bool(item["evidence_sufficient"]),
                    "first_sufficient_step": record.get("first_sufficient_step"),
                    "never_sufficient": not bool(record.get("sufficient_evidence_reached")),
                    "final_coverage_ratio": float(record["final_coverage_ratio"]),
                }
    return lookup


def sentence_count_lookup(frame: pd.DataFrame) -> dict[tuple[str, str, int], float]:
    lookup = {}
    for row in frame.itertuples(index=False):
        lookup[(row.question_id, row.condition, int(row.step))] = float(row.n_unique_sentences)
    return lookup


def verify_coverage_monotonic(frame: pd.DataFrame) -> dict[str, Any]:
    decreases = 0
    checked = 0
    for (_, _), group in frame.groupby(["question_id", "condition"], sort=False):
        ordered = group.sort_values("step")
        previous = None
        previous_sufficient = False
        for row in ordered.itertuples(index=False):
            checked += 1
            coverage = float(row.coverage_ratio)
            sufficient = bool(row.evidence_sufficient)
            if previous is not None and coverage + 1e-12 < previous:
                decreases += 1
            if previous_sufficient and not sufficient:
                decreases += 1
            previous = coverage
            previous_sufficient = previous_sufficient or sufficient
    if decreases:
        raise RuntimeError(f"Supporting-fact coverage decreased on {decreases} later states.")
    return {"checked_states": checked, "coverage_decreases": 0, "monotonic": True}


def attach_evidence_fields(
    replay: dict[str, Any],
    evidence_lookup: dict[tuple[str, str, int], dict[str, Any]],
    sentences: dict[tuple[str, str, int], float],
) -> dict[str, Any]:
    row = enrich_replay_row(replay)
    key = (row["question_id"], row["condition"], int(row["stopping_step"]))
    evidence = evidence_lookup[key]
    n_sentences = float(sentences[key])
    retrieved = int(evidence["retrieved_supporting_facts"])
    required = int(evidence["required_supporting_facts"])
    recall = float(evidence["coverage_ratio"])
    precision = None if n_sentences <= 0 else retrieved / n_sentences
    recoverable = not bool(row["never_sufficient"])
    complete = bool(row["evidence_sufficient_at_stop"])
    if complete and not recoverable:
        raise RuntimeError(
            "A trajectory ended with complete evidence even though full-budget "
            "retrieval never reached sufficiency."
        )
    row.update(
        {
            "required_supporting_facts": required,
            "retrieved_supporting_facts": retrieved,
            "missing_supporting_facts": int(evidence["missing_supporting_facts"]),
            "supporting_fact_recall": recall,
            "supporting_fact_precision": precision,
            "n_unique_sentences": n_sentences,
            "recoverable_trajectory": recoverable,
            "complete_evidence_at_termination": complete,
            "preserved_achievable_evidence": bool(recoverable and complete),
            "recoverable_evidence_loss": bool(recoverable and not complete),
            "unrecoverable_retrieval_failure": not recoverable,
        }
    )
    if abs(float(row["coverage_at_stop"]) - recall) > 1e-9:
        raise RuntimeError("Replay coverage_at_stop disagrees with supporting-fact recall.")
    return row


def enrich_evidence_replay(
    results: list[dict[str, Any]],
    evidence_lookup: dict[tuple[str, str, int], dict[str, Any]],
    sentences: dict[tuple[str, str, int], float],
) -> list[dict[str, Any]]:
    return [attach_evidence_fields(row, evidence_lookup, sentences) for row in results]


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def _recall_distribution(values: list[float]) -> dict[str, Any]:
    counts = {name: 0 for name, _, _ in RECALL_BINS}
    for value in values:
        if value <= 0.0 + 1e-12:
            counts["0.00"] += 1
        elif abs(value - 0.5) <= 1e-12:
            counts["0.50"] += 1
        elif value >= 1.0 - 1e-12:
            counts["1.00"] += 1
        elif value < 0.5:
            counts["(0.00, 0.50)"] += 1
        else:
            counts["(0.50, 1.00)"] += 1
    n = len(values) or 1
    return {
        "counts": counts,
        "rates": {name: counts[name] / n for name in counts},
        "quantiles": {
            "p10": float(np.quantile(values, 0.10)) if values else None,
            "p25": float(np.quantile(values, 0.25)) if values else None,
            "p50": float(np.quantile(values, 0.50)) if values else None,
            "p75": float(np.quantile(values, 0.75)) if values else None,
            "p90": float(np.quantile(values, 0.90)) if values else None,
        },
    }


def aggregate_evidence_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n_trajectories": 0}
    n_complete = sum(1 for row in results if row["complete_evidence_at_termination"])
    n_premature = sum(1 for row in results if row.get("premature_stop"))
    n_correct = sum(1 for row in results if row.get("correct_stop"))
    n_recoverable_premature = sum(1 for row in results if row.get("recoverable_premature_stop"))
    n_unrecoverable_premature = sum(
        1 for row in results if row.get("unrecoverable_premature_stop")
    )
    n_budget = sum(1 for row in results if row.get("budget_exhausted"))
    n_insufficient = sum(1 for row in results if row.get("insufficient_evidence_termination"))
    n_issued = sum(1 for row in results if row.get("issued_stop"))
    recoverable = [row for row in results if row["recoverable_trajectory"]]
    unrecoverable = [row for row in results if row["unrecoverable_retrieval_failure"]]
    n_recoverable = len(recoverable)
    n_preserved = sum(1 for row in recoverable if row["complete_evidence_at_termination"])
    n_recoverable_loss = n_recoverable - n_preserved
    n_recoverable_premature_in_group = sum(
        1 for row in recoverable if row.get("recoverable_premature_stop")
    )
    recalls = [float(row["supporting_fact_recall"]) for row in results]
    precisions = [
        float(row["supporting_fact_precision"])
        for row in results
        if row.get("supporting_fact_precision") is not None
    ]
    missing = [float(row["missing_supporting_facts"]) for row in results]
    executed = [float(row["executed_steps"]) for row in results]
    preservation = None if n_recoverable == 0 else n_preserved / n_recoverable
    return {
        "n_trajectories": n,
        "n_questions": len({row["question_id"] for row in results}),
        "complete_evidence_at_termination": n_complete / n,
        "complete_evidence_n": n_complete,
        "evidence_sufficiency_at_termination": n_complete / n,
        "mean_supporting_fact_recall": float(np.mean(recalls)),
        "supporting_fact_recall_distribution": _recall_distribution(recalls),
        "mean_supporting_fact_precision": _mean(precisions),
        "precision_note": (
            "Precision uses annotated HotpotQA supporting sentences over unique "
            "retrieved sentences. Non-annotated sentences are not automatically irrelevant."
        ),
        "mean_missing_supporting_facts": float(np.mean(missing)),
        "insufficient_evidence_termination_rate": n_insufficient / n,
        "insufficient_evidence_termination_n": n_insufficient,
        "premature_stop_rate": n_premature / n,
        "premature_stop_n": n_premature,
        "correct_stop_rate": n_correct / n,
        "correct_stop_n": n_correct,
        "recoverable_premature_stop_rate": n_recoverable_premature / n,
        "recoverable_premature_stop_n": n_recoverable_premature,
        "unrecoverable_premature_stop_rate": n_unrecoverable_premature / n,
        "unrecoverable_premature_stop_n": n_unrecoverable_premature,
        "avg_retrieval_steps": float(np.mean(executed)),
        "budget_exhaustion_rate": n_budget / n,
        "controller_stop_rate": n_issued / n,
        "n_recoverable_trajectories": n_recoverable,
        "n_unrecoverable_trajectories": len(unrecoverable),
        "unrecoverable_retrieval_failure_rate": len(unrecoverable) / n,
        "achievable_evidence_preservation": preservation,
        "achievable_evidence_preservation_n": n_preserved,
        "achievable_evidence_preservation_denominator": n_recoverable,
        "recoverable_evidence_loss_n": n_recoverable_loss,
        "recoverable_evidence_loss_rate": n_recoverable_loss / n,
        "recoverable_premature_stop_rate_within_recoverable": (
            None
            if n_recoverable == 0
            else n_recoverable_premature_in_group / n_recoverable
        ),
        "mean_recall_on_unrecoverable": _mean(
            [float(row["supporting_fact_recall"]) for row in unrecoverable]
        ),
        "rarely_issues_stop": (
            (n_budget / n) >= 0.80 or float(np.mean(executed)) >= 5.50
        ),
        "full_budget_evidence_ceiling": n_recoverable / n,
    }


def summarise_evidence(results: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in results:
        grouped[row["condition"]].append(row)
    by_condition = {
        condition: aggregate_evidence_metrics(rows) for condition, rows in grouped.items()
    }
    summary = {
        "aggregate": aggregate_evidence_metrics(results),
        "by_condition": by_condition,
    }
    if by_condition:
        worst = min(
            by_condition.items(),
            key=lambda item: item[1]["complete_evidence_at_termination"],
        )
        summary["worst_condition"] = {
            "condition": worst[0],
            "complete_evidence_at_termination": worst[1]["complete_evidence_at_termination"],
            "mean_supporting_fact_recall": worst[1]["mean_supporting_fact_recall"],
            "achievable_evidence_preservation": worst[1]["achievable_evidence_preservation"],
            "premature_stop_rate": worst[1]["premature_stop_rate"],
            "recoverable_premature_stop_rate": worst[1]["recoverable_premature_stop_rate"],
            "avg_retrieval_steps": worst[1]["avg_retrieval_steps"],
            "insufficient_evidence_termination_rate": worst[1][
                "insufficient_evidence_termination_rate"
            ],
            "full_budget_evidence_ceiling": worst[1]["full_budget_evidence_ceiling"],
        }
    return summary


def build_trajectory_payloads(frame: pd.DataFrame) -> list[dict[str, Any]]:
    work = frame.reset_index(drop=True)
    records = trajectory_records(work)
    payloads = []
    offset_lookup = {index: position for position, index in enumerate(work.index)}
    for record in records:
        positions = [offset_lookup[index] for index in record["indices"]]
        rows = [work.iloc[position] for position in positions]
        steps = [
            {
                "step": int(row["step"]),
                "evidence_sufficient": bool(row["evidence_sufficient"]),
                "coverage_ratio": float(row["coverage_ratio"]),
            }
            for row in rows
        ]
        payloads.append(
            {
                "question_id": record["question_id"],
                "condition": record["condition"],
                "record": record,
                "rows": rows,
                "positions": positions,
                "steps": steps,
            }
        )
    return payloads


def replay_probability_payloads(
    payloads: list[dict[str, Any]],
    probabilities: np.ndarray,
    threshold: float,
    max_loops: int,
    evidence_lookup: dict[tuple[str, str, int], dict[str, Any]],
    sentences: dict[tuple[str, str, int], float],
) -> list[dict[str, Any]]:
    results = []
    for payload in payloads:
        traj_probs = [float(probabilities[position]) for position in payload["positions"]]
        replay = replay_one_trajectory(payload["steps"], traj_probs, threshold, max_loops)
        replay["question_id"] = payload["question_id"]
        replay["condition"] = payload["condition"]
        replay["n_available_steps"] = payload["record"]["n_steps"]
        results.append(attach_evidence_fields(replay, evidence_lookup, sentences))
    return results


def point_from_evidence_summary(
    name: str,
    operating_id: str,
    summary: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    aggregate = summary["aggregate"]
    payload = {
        "controller": name,
        "operating_id": operating_id,
        "complete_evidence_at_termination": aggregate["complete_evidence_at_termination"],
        "evidence_sufficiency_at_termination": aggregate["evidence_sufficiency_at_termination"],
        "mean_supporting_fact_recall": aggregate["mean_supporting_fact_recall"],
        "mean_supporting_fact_precision": aggregate["mean_supporting_fact_precision"],
        "mean_missing_supporting_facts": aggregate["mean_missing_supporting_facts"],
        "achievable_evidence_preservation": aggregate["achievable_evidence_preservation"],
        "premature_stop_rate": aggregate["premature_stop_rate"],
        "recoverable_premature_stop_rate": aggregate["recoverable_premature_stop_rate"],
        "recoverable_premature_stop_rate_within_recoverable": aggregate[
            "recoverable_premature_stop_rate_within_recoverable"
        ],
        "correct_stop_rate": aggregate["correct_stop_rate"],
        "avg_retrieval_steps": aggregate["avg_retrieval_steps"],
        "budget_exhaustion_rate": aggregate["budget_exhaustion_rate"],
        "insufficient_evidence_termination_rate": aggregate[
            "insufficient_evidence_termination_rate"
        ],
        "controller_stop_rate": aggregate["controller_stop_rate"],
        "rarely_issues_stop": aggregate["rarely_issues_stop"],
        "n_recoverable_trajectories": aggregate["n_recoverable_trajectories"],
        "n_unrecoverable_trajectories": aggregate["n_unrecoverable_trajectories"],
        "recoverable_evidence_loss_rate": aggregate["recoverable_evidence_loss_rate"],
        "full_budget_evidence_ceiling": aggregate["full_budget_evidence_ceiling"],
        "worst_condition": summary.get("worst_condition"),
        "by_condition": {
            condition: {
                "complete_evidence_at_termination": block["complete_evidence_at_termination"],
                "mean_supporting_fact_recall": block["mean_supporting_fact_recall"],
                "achievable_evidence_preservation": block["achievable_evidence_preservation"],
                "premature_stop_rate": block["premature_stop_rate"],
                "recoverable_premature_stop_rate": block["recoverable_premature_stop_rate"],
                "avg_retrieval_steps": block["avg_retrieval_steps"],
                "insufficient_evidence_termination_rate": block[
                    "insufficient_evidence_termination_rate"
                ],
                "full_budget_evidence_ceiling": block["full_budget_evidence_ceiling"],
                "mean_missing_supporting_facts": block["mean_missing_supporting_facts"],
            }
            for condition, block in summary.get("by_condition", {}).items()
        },
    }
    if extra:
        payload.update(extra)
    return payload


def rarely_issues_stop(point: dict[str, Any], cfg: dict[str, Any] | None = None) -> bool:
    settings = (cfg or {}).get("operating_points") or cfg or {}
    exhaustion = float(settings.get("rarely_stop_budget_exhaustion_rate", 0.80))
    steps = float(settings.get("rarely_stop_avg_steps", 5.50))
    return (
        float(point.get("budget_exhaustion_rate") or 0.0) >= exhaustion
        or float(point.get("avg_retrieval_steps") or 0.0) >= steps
        or bool(point.get("rarely_issues_stop"))
    )


def select_evidence_first_point(
    points: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not points:
        return {"selected": None, "note": "No operating points available."}
    adaptive = [point for point in points if not rarely_issues_stop(point, cfg)]
    pool = adaptive or points
    selected = max(
        pool,
        key=lambda point: (
            float(point["complete_evidence_at_termination"]),
            float(point["mean_supporting_fact_recall"]),
            -float(point["recoverable_premature_stop_rate"]),
            float(
                (point.get("worst_condition") or {}).get(
                    "complete_evidence_at_termination", 0.0
                )
            ),
            -float(point["avg_retrieval_steps"]),
        ),
    )
    return {
        "selected": selected,
        "n_candidates": len(points),
        "n_adaptive": len(adaptive),
        "used_rarely_stop_fallback": not bool(adaptive),
        "rule": (
            "Among adaptive operating points, maximise complete-evidence "
            "termination, then supporting-fact recall, then minimise recoverable "
            "premature stops, then maximise worst-condition sufficiency, then "
            "minimise average retrieval steps."
        ),
    }


def select_preservation_point(
    points: list[dict[str, Any]],
    target: float,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    qualifying = [
        point
        for point in points
        if point.get("achievable_evidence_preservation") is not None
        and float(point["achievable_evidence_preservation"]) + 1e-12 >= target
    ]
    if not qualifying:
        nearest = max(
            points,
            key=lambda point: (
                float(point.get("achievable_evidence_preservation") or 0.0),
                -float(point["avg_retrieval_steps"]),
            ),
        )
        return {
            "feasible": False,
            "target": target,
            "selected": None,
            "nearest": nearest,
            "note": "No operating point reached the preservation target.",
        }
    adaptive = [point for point in qualifying if not rarely_issues_stop(point, cfg)]
    pool = adaptive or qualifying
    selected = min(
        pool,
        key=lambda point: (
            float(point["avg_retrieval_steps"]),
            float(point["recoverable_premature_stop_rate"]),
            -float(point["complete_evidence_at_termination"]),
        ),
    )
    return {
        "feasible": True,
        "target": target,
        "selected": selected,
        "n_qualifying": len(qualifying),
        "n_adaptive_qualifying": len(adaptive),
        "rarely_issues_stop": rarely_issues_stop(selected, cfg),
        "used_rarely_stop_fallback": not bool(adaptive),
    }


def match_evidence_operating_point(
    points: list[dict[str, Any]],
    target: float,
    tolerance: float,
) -> dict[str, Any]:
    if not points:
        return {
            "matched": False,
            "target_evidence": target,
            "selected": None,
            "note": "No operating points available.",
        }
    within = [
        point
        for point in points
        if abs(float(point["complete_evidence_at_termination"]) - target) <= tolerance + 1e-12
    ]
    if within:
        selected = min(
            within,
            key=lambda point: (
                abs(float(point["complete_evidence_at_termination"]) - target),
                float(point["avg_retrieval_steps"]),
                float(point["premature_stop_rate"]),
            ),
        )
        return {
            "matched": True,
            "target_evidence": target,
            "tolerance": tolerance,
            "actual_evidence": selected["complete_evidence_at_termination"],
            "evidence_difference": selected["complete_evidence_at_termination"] - target,
            "selected": selected,
        }
    nearest = min(
        points,
        key=lambda point: abs(float(point["complete_evidence_at_termination"]) - target),
    )
    return {
        "matched": False,
        "target_evidence": target,
        "tolerance": tolerance,
        "actual_evidence": nearest["complete_evidence_at_termination"],
        "evidence_difference": nearest["complete_evidence_at_termination"] - target,
        "selected": nearest,
        "note": (
            "No operating point fell inside the matching tolerance. The nearest "
            "available point is reported with its actual evidence difference."
        ),
    }


def match_cost_evidence_point(
    points: list[dict[str, Any]],
    target_steps: float,
    tolerance: float,
) -> dict[str, Any]:
    if not points:
        return {
            "matched": False,
            "target_steps": target_steps,
            "selected": None,
            "note": "No operating points available.",
        }
    within = [
        point
        for point in points
        if abs(float(point["avg_retrieval_steps"]) - target_steps) <= tolerance + 1e-12
    ]
    if within:
        selected = min(
            within,
            key=lambda point: (
                abs(float(point["avg_retrieval_steps"]) - target_steps),
                -float(point["complete_evidence_at_termination"]),
                float(point["premature_stop_rate"]),
            ),
        )
        return {
            "matched": True,
            "target_steps": target_steps,
            "tolerance": tolerance,
            "actual_steps": selected["avg_retrieval_steps"],
            "cost_difference": selected["avg_retrieval_steps"] - target_steps,
            "selected": selected,
        }
    nearest = min(
        points,
        key=lambda point: abs(float(point["avg_retrieval_steps"]) - target_steps),
    )
    return {
        "matched": False,
        "target_steps": target_steps,
        "tolerance": tolerance,
        "actual_steps": nearest["avg_retrieval_steps"],
        "cost_difference": nearest["avg_retrieval_steps"] - target_steps,
        "selected": nearest,
        "note": (
            "No operating point fell inside the matching tolerance. The nearest "
            "available point is reported with its actual cost difference."
        ),
    }


def question_evidence_table(results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        grouped.setdefault(row["question_id"], []).append(row)
    table = {}
    for question_id, rows in grouped.items():
        n = len(rows)
        recoverable = [row for row in rows if row["recoverable_trajectory"]]
        n_recoverable = len(recoverable)
        table[question_id] = {
            "n": float(n),
            "complete_evidence_at_termination": sum(
                1 for row in rows if row["complete_evidence_at_termination"]
            )
            / n,
            "mean_supporting_fact_recall": float(
                np.mean([row["supporting_fact_recall"] for row in rows])
            ),
            "achievable_evidence_preservation": (
                float("nan")
                if n_recoverable == 0
                else sum(1 for row in recoverable if row["complete_evidence_at_termination"])
                / n_recoverable
            ),
            "recoverable_premature_stop_rate": sum(
                1 for row in rows if row.get("recoverable_premature_stop")
            )
            / n,
            "premature_stop_rate": sum(1 for row in rows if row.get("premature_stop")) / n,
            "avg_retrieval_steps": float(np.mean([row["executed_steps"] for row in rows])),
            "n_recoverable": float(n_recoverable),
            "n_preserved": float(
                sum(1 for row in recoverable if row["complete_evidence_at_termination"])
            ),
        }
    return table


def grouped_bootstrap_metric_delta(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    metric: str,
    *,
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    by_q_a: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_q_b: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results_a:
        by_q_a[row["question_id"]].append(row)
    for row in results_b:
        by_q_b[row["question_id"]].append(row)
    question_ids = sorted(set(by_q_a) & set(by_q_b))
    if not question_ids:
        raise ValueError("No overlapping questions for paired bootstrap.")

    def metric_value(rows: list[dict[str, Any]]) -> float:
        summary = aggregate_evidence_metrics(rows)
        value = summary[metric]
        if value is None:
            return float("nan")
        return float(value)

    observed = metric_value(results_b) - metric_value(results_a)
    rng = np.random.RandomState(seed)
    n = len(question_ids)
    deltas = np.empty(iterations, dtype=float)
    for index in range(iterations):
        sampled = rng.choice(question_ids, size=n, replace=True)
        rows_a = [item for qid in sampled for item in by_q_a[qid]]
        rows_b = [item for qid in sampled for item in by_q_b[qid]]
        deltas[index] = metric_value(rows_b) - metric_value(rows_a)
    return {
        "metric": metric,
        "delta_b_minus_a": observed,
        "ci95_low": float(np.nanpercentile(deltas, 2.5)),
        "ci95_high": float(np.nanpercentile(deltas, 97.5)),
        "iterations": iterations,
        "n_questions": n,
        "seed": seed,
        "excludes_zero": bool(
            np.nanpercentile(deltas, 2.5) > 0 or np.nanpercentile(deltas, 97.5) < 0
        ),
        "note": (
            "Positive delta means model B is higher than model A. Questions are "
            "resampled as groups so condition-specific trajectories stay together. "
            "These intervals are exploratory development findings."
        ),
    }


def unique_operating_points(points: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    unique = []
    for point in points:
        key = (
            point.get("controller"),
            point.get("operating_id"),
            round(float(point["complete_evidence_at_termination"]), 6),
            round(float(point["avg_retrieval_steps"]), 6),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(point)
    return unique
