"""Reliability, retrieval-cost, and Pareto operating-point comparisons."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from src.controller_diagnostics import summarise_enriched


def rarely_issues_stop(metrics: dict[str, Any], cfg: dict[str, Any] | None = None) -> bool:
    exhaustion = float((cfg or {}).get("rarely_stop_budget_exhaustion_rate", 0.80))
    steps = float((cfg or {}).get("rarely_stop_avg_steps", 5.50))
    return (
        float(metrics.get("budget_exhaustion_rate") or 0.0) >= exhaustion
        or float(metrics.get("avg_retrieval_steps") or 0.0) >= steps
    )


def point_from_summary(
    name: str,
    operating_id: str,
    summary: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    aggregate = summary["aggregate"]
    payload = {
        "controller": name,
        "operating_id": operating_id,
        "premature_stop_rate": aggregate["premature_stop_rate"],
        "correct_stop_rate": aggregate["correct_stop_rate"],
        "evidence_sufficiency_at_termination": aggregate[
            "evidence_sufficiency_at_termination"
        ],
        "avg_retrieval_steps": aggregate["avg_retrieval_steps"],
        "budget_exhaustion_rate": aggregate["budget_exhaustion_rate"],
        "recoverable_premature_stop_rate": aggregate.get(
            "recoverable_premature_stop_rate"
        ),
        "unrecoverable_premature_stop_rate": aggregate.get(
            "unrecoverable_premature_stop_rate"
        ),
        "insufficient_evidence_termination_rate": aggregate.get(
            "insufficient_evidence_termination_rate"
        ),
        "avg_extra_steps_when_sufficient_reached": aggregate.get(
            "avg_extra_steps_when_sufficient_reached"
        ),
        "controller_stop_rate": aggregate.get("controller_stop_rate"),
        "rarely_issues_stop": aggregate.get("rarely_issues_stop"),
        "worst_condition": summary.get("worst_condition"),
        "by_condition": {
            condition: {
                "premature_stop_rate": block["premature_stop_rate"],
                "recoverable_premature_stop_rate": block.get(
                    "recoverable_premature_stop_rate"
                ),
                "correct_stop_rate": block["correct_stop_rate"],
                "evidence_sufficiency_at_termination": block[
                    "evidence_sufficiency_at_termination"
                ],
                "avg_retrieval_steps": block["avg_retrieval_steps"],
                "avg_extra_steps_when_sufficient_reached": block.get(
                    "avg_extra_steps_when_sufficient_reached"
                ),
                "budget_exhaustion_rate": block["budget_exhaustion_rate"],
                "insufficient_evidence_termination_rate": block.get(
                    "insufficient_evidence_termination_rate"
                ),
            }
            for condition, block in summary.get("by_condition", {}).items()
        },
    }
    if extra:
        payload.update(extra)
    return payload


def select_reliability_operating_point(
    points: list[dict[str, Any]],
    max_premature_stop_rate: float,
) -> dict[str, Any]:
    qualifying = [
        point
        for point in points
        if point["premature_stop_rate"] <= max_premature_stop_rate + 1e-12
    ]
    if not qualifying:
        nearest = min(
            points,
            key=lambda point: (
                point["premature_stop_rate"],
                point["avg_retrieval_steps"],
                -point["evidence_sufficiency_at_termination"],
            ),
        )
        return {
            "feasible": False,
            "constraint": max_premature_stop_rate,
            "selected": None,
            "nearest": nearest,
            "note": "No operating point met the premature-stop constraint.",
        }
    selected = min(
        qualifying,
        key=lambda point: (
            point["avg_retrieval_steps"],
            -point["evidence_sufficiency_at_termination"],
            -point["correct_stop_rate"],
            point["premature_stop_rate"],
        ),
    )
    return {
        "feasible": True,
        "constraint": max_premature_stop_rate,
        "selected": selected,
        "n_qualifying": len(qualifying),
        "rarely_issues_stop": bool(selected.get("rarely_issues_stop")),
        "note": (
            "Selected the qualifying operating point with the fewest average "
            "retrieval steps. A low premature-stop rate obtained by rarely "
            "issuing STOP is flagged rather than treated as automatic success."
        ),
    }


def match_cost_operating_point(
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
        if abs(point["avg_retrieval_steps"] - target_steps) <= tolerance + 1e-12
    ]
    if within:
        selected = min(
            within,
            key=lambda point: (
                abs(point["avg_retrieval_steps"] - target_steps),
                point["premature_stop_rate"],
                -point["evidence_sufficiency_at_termination"],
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
        key=lambda point: abs(point["avg_retrieval_steps"] - target_steps),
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


def dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
    better_or_equal = (
        a["premature_stop_rate"] <= b["premature_stop_rate"] + 1e-12
        and a["avg_retrieval_steps"] <= b["avg_retrieval_steps"] + 1e-12
        and a["evidence_sufficiency_at_termination"]
        >= b["evidence_sufficiency_at_termination"] - 1e-12
    )
    strictly_better = (
        a["premature_stop_rate"] < b["premature_stop_rate"] - 1e-12
        or a["avg_retrieval_steps"] < b["avg_retrieval_steps"] - 1e-12
        or a["evidence_sufficiency_at_termination"]
        > b["evidence_sufficiency_at_termination"] + 1e-12
    )
    return better_or_equal and strictly_better


def pareto_front(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    front = []
    for candidate in points:
        if any(
            dominates(other, candidate)
            for other in points
            if other is not candidate
        ):
            continue
        front.append(candidate)
    front.sort(
        key=lambda point: (
            point["premature_stop_rate"],
            point["avg_retrieval_steps"],
            -point["evidence_sufficiency_at_termination"],
        )
    )
    return front


def unique_operating_points(points: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    unique = []
    for point in points:
        key = (
            round(float(point["premature_stop_rate"]), 6),
            round(float(point["avg_retrieval_steps"]), 6),
            round(float(point["evidence_sufficiency_at_termination"]), 6),
            point.get("operating_id"),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(point)
    return unique


def protocol_tables(
    sweeps: dict[str, list[dict[str, Any]]],
    *,
    reliability_targets: list[float],
    cost_targets: list[float],
    cost_tolerance: float,
) -> dict[str, Any]:
    protocol_a = {}
    protocol_b = {}
    for name, points in sweeps.items():
        protocol_a[name] = {
            f"{target:.2f}": select_reliability_operating_point(points, target)
            for target in reliability_targets
        }
        protocol_b[name] = {
            f"{target:.1f}": match_cost_operating_point(points, target, cost_tolerance)
            for target in cost_targets
        }
    all_points = [point for points in sweeps.values() for point in points]
    return {
        "protocol_a_equivalent_reliability": protocol_a,
        "protocol_b_equivalent_cost": protocol_b,
        "protocol_c_pareto": {
            "definition": (
                "A point dominates another when it has a lower or equal "
                "premature-stop rate, lower or equal average retrieval steps, "
                "and higher or equal evidence sufficiency at termination, with "
                "at least one strict improvement."
            ),
            "front": pareto_front(unique_operating_points(all_points)),
            "front_by_controller": {
                name: pareto_front(points) for name, points in sweeps.items()
            },
        },
    }


def dense_thresholds(start: float, stop: float, step: float) -> list[float]:
    values = []
    current = start
    while current <= stop + 1e-12:
        values.append(round(current, 10))
        current += step
    return values


def question_metric_table(results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        grouped.setdefault(row["question_id"], []).append(row)
    table = {}
    for question_id, rows in grouped.items():
        n = len(rows)
        table[question_id] = {
            "n": float(n),
            "premature_stop_rate": sum(1 for row in rows if row["premature_stop"]) / n,
            "avg_retrieval_steps": float(np.mean([row["executed_steps"] for row in rows])),
            "evidence_sufficiency_at_termination": sum(
                1 for row in rows if row["evidence_sufficient_at_stop"]
            )
            / n,
            "correct_stop_rate": sum(1 for row in rows if row["correct_stop"]) / n,
            "recoverable_premature_stop_rate": sum(
                1 for row in rows if row.get("recoverable_premature_stop")
            )
            / n,
        }
    return table


def fast_question_grouped_bootstrap_delta(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    metric: str,
    *,
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    table_a = question_metric_table(results_a)
    table_b = question_metric_table(results_b)
    question_ids = sorted(set(table_a) & set(table_b))
    if not question_ids:
        raise ValueError("No overlapping questions for paired bootstrap.")
    a_vals = np.array([table_a[qid][metric] for qid in question_ids], dtype=float)
    b_vals = np.array([table_b[qid][metric] for qid in question_ids], dtype=float)
    observed = float(b_vals.mean() - a_vals.mean())
    rng = np.random.RandomState(seed)
    deltas = np.empty(iterations, dtype=float)
    n = len(question_ids)
    for index in range(iterations):
        sample = rng.randint(0, n, size=n)
        deltas[index] = float(b_vals[sample].mean() - a_vals[sample].mean())
    return {
        "metric": metric,
        "delta_b_minus_a": observed,
        "ci95_low": float(np.percentile(deltas, 2.5)),
        "ci95_high": float(np.percentile(deltas, 97.5)),
        "iterations": iterations,
        "n_questions": n,
        "seed": seed,
        "note": (
            "Positive delta means model B is higher than model A. Questions are "
            "resampled as groups so condition-specific trajectories stay together. "
            "These intervals are development evidence."
        ),
    }
