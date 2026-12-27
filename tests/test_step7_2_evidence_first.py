"""Unit tests for the Step 7.2 evidence sufficiency-first review.

These tests use synthetic trajectories and development split metadata.
They do not load the sealed fresh test.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller_diagnostics import enrich_replay_row, fixed_k_replay
from src.controller_eval import replay_one_trajectory
from src.controller_evidence import (
    aggregate_evidence_metrics,
    attach_evidence_fields,
    grouped_bootstrap_metric_delta,
    load_step7_2_config,
    match_cost_evidence_point,
    match_evidence_operating_point,
    select_evidence_first_point,
    select_preservation_point,
    summarise_evidence,
    verify_coverage_monotonic,
)
from src.controller_features import assert_not_sealed_path
from src.development_trajectories import load_split_ids, resolve_path


def _replay(
    *,
    question_id: str,
    condition: str,
    flags: list[bool],
    recalls: list[float],
    stop_at: int | None,
) -> dict:
    steps = [
        {
            "step": index,
            "evidence_sufficient": flag,
            "coverage_ratio": recalls[index],
        }
        for index, flag in enumerate(flags)
    ]
    probabilities = [0.1] * len(flags)
    if stop_at is not None:
        probabilities[stop_at] = 0.9
    replay = replay_one_trajectory(steps, probabilities, 0.5, 6)
    replay["question_id"] = question_id
    replay["condition"] = condition
    replay["n_available_steps"] = len(flags)
    return enrich_replay_row(replay)


def _attach(replay: dict, required: int = 2) -> dict:
    step = int(replay["stopping_step"])
    recall = float(replay["coverage_at_stop"])
    retrieved = int(round(recall * required))
    lookup = {
        (replay["question_id"], replay["condition"], step): {
            "required_supporting_facts": required,
            "retrieved_supporting_facts": retrieved,
            "missing_supporting_facts": required - retrieved,
            "coverage_ratio": recall,
            "evidence_sufficient": bool(replay["evidence_sufficient_at_stop"]),
            "first_sufficient_step": replay["first_sufficient_step"],
            "never_sufficient": replay["never_sufficient"],
            "final_coverage_ratio": 1.0 if not replay["never_sufficient"] else recall,
        }
    }
    sentences = {(replay["question_id"], replay["condition"], step): 6.0}
    return attach_evidence_fields(replay, lookup, sentences)


def test_split_isolation_and_sealed_path_guard():
    ids = load_split_ids(resolve_path("data/expanded/split_manifest.json"))
    train, validation, test = set(ids["train"]), set(ids["validation"]), set(ids["test"])
    assert len(train) == 1000
    assert len(validation) == 300
    assert len(test) == 500
    assert not (train & validation)
    assert not (train & test)
    assert not (validation & test)
    cfg = load_step7_2_config()
    sealed = resolve_path(cfg["sealed_fresh_test"])
    assert "sealed" in sealed.parts
    source = Path(__file__).resolve().parents[1] / "src" / "controller_evidence.py"
    text = source.read_text(encoding="utf-8")
    assert "fresh_test.json" not in text
    try:
        assert_not_sealed_path(sealed)
        raise AssertionError("Sealed path guard did not fire.")
    except PermissionError:
        pass
    frozen = resolve_path("outputs/expanded/final_controller/final_controller_config.json")
    payload = frozen.read_text(encoding="utf-8")
    assert '"frozen": true' in payload
    assert "rule_adaptive_dual_0.70_bump_0.10" in payload


def test_supporting_fact_recall_and_complete_evidence():
    complete = _attach(
        _replay(
            question_id="q1",
            condition="normal",
            flags=[False, True, True],
            recalls=[0.5, 1.0, 1.0],
            stop_at=1,
        )
    )
    partial = _attach(
        _replay(
            question_id="q2",
            condition="normal",
            flags=[False, False, False],
            recalls=[0.0, 0.5, 0.5],
            stop_at=1,
        )
    )
    assert complete["supporting_fact_recall"] == 1.0
    assert complete["complete_evidence_at_termination"] is True
    assert complete["missing_supporting_facts"] == 0
    assert partial["supporting_fact_recall"] == 0.5
    assert partial["complete_evidence_at_termination"] is False
    assert partial["missing_supporting_facts"] == 1
    summary = aggregate_evidence_metrics([complete, partial])
    assert summary["complete_evidence_at_termination"] == 0.5
    assert summary["mean_supporting_fact_recall"] == 0.75
    assert summary["mean_missing_supporting_facts"] == 0.5
    assert abs(summary["mean_supporting_fact_precision"] - (2 / 6 + 1 / 6) / 2) < 1e-12


def test_recoverable_identification_and_preservation():
    preserved = _attach(
        _replay(
            question_id="q1",
            condition="normal",
            flags=[False, True, True],
            recalls=[0.5, 1.0, 1.0],
            stop_at=1,
        )
    )
    lost = _attach(
        _replay(
            question_id="q2",
            condition="normal",
            flags=[False, False, True],
            recalls=[0.0, 0.5, 1.0],
            stop_at=1,
        )
    )
    unrecoverable = _attach(
        _replay(
            question_id="q3",
            condition="normal",
            flags=[False, False, False],
            recalls=[0.0, 0.5, 0.5],
            stop_at=1,
        )
    )
    assert preserved["recoverable_trajectory"] is True
    assert lost["recoverable_trajectory"] is True
    assert lost["recoverable_premature_stop"] is True
    assert unrecoverable["recoverable_trajectory"] is False
    assert unrecoverable["unrecoverable_retrieval_failure"] is True
    summary = aggregate_evidence_metrics([preserved, lost, unrecoverable])
    assert summary["n_recoverable_trajectories"] == 2
    assert summary["achievable_evidence_preservation_n"] == 1
    assert summary["achievable_evidence_preservation_denominator"] == 2
    assert summary["achievable_evidence_preservation"] == 0.5
    assert summary["complete_evidence_at_termination"] == 1 / 3


def test_first_stop_and_insufficient_budget_exhaustion():
    stopped = _replay(
        question_id="q1",
        condition="normal",
        flags=[False, True, True],
        recalls=[0.5, 1.0, 1.0],
        stop_at=0,
    )
    assert stopped["stopping_step"] == 0
    assert stopped["premature_stop"] is True
    exhausted = _replay(
        question_id="q2",
        condition="normal",
        flags=[False, False, False, False, False, False],
        recalls=[0.0, 0.0, 0.5, 0.5, 0.5, 0.5],
        stop_at=None,
    )
    assert exhausted["issued_stop"] is False
    assert exhausted["budget_exhausted"] is True
    assert exhausted["insufficient_evidence_termination"] is True
    attached = _attach(exhausted)
    summary = aggregate_evidence_metrics([attached])
    assert summary["insufficient_evidence_termination_rate"] == 1.0
    assert summary["premature_stop_rate"] == 0.0


def test_condition_aggregation_and_fixed_budget():
    rows = []
    for condition, flags, recalls in (
        ("normal", [False, True], [0.5, 1.0]),
        ("distractor", [False, False], [0.0, 0.5]),
    ):
        rows.append(
            _attach(
                _replay(
                    question_id="q1",
                    condition=condition,
                    flags=flags,
                    recalls=recalls,
                    stop_at=None,
                )
            )
        )
    summary = summarise_evidence(rows)
    assert summary["by_condition"]["normal"]["complete_evidence_at_termination"] == 1.0
    assert summary["by_condition"]["distractor"]["complete_evidence_at_termination"] == 0.0
    assert summary["worst_condition"]["condition"] == "distractor"

    frame_rows = []
    for step, flag, recall in ((0, False, 0.5), (1, True, 1.0), (2, True, 1.0)):
        frame_rows.append(
            {
                "question_id": "q9",
                "condition": "normal",
                "step": step,
                "retrieval_step": step,
                "jev_score": 0.2,
                "evidence_sufficient": flag,
                "coverage_ratio": recall,
                "label_stop": int(flag),
                "entity_accum_unique_count": 4.0,
                "n_unique_titles": 3.0,
                "question_keyword_coverage": 0.5,
                "bm25_mean_ratio_to_first": 1.0,
            }
        )
    replay = fixed_k_replay(pd.DataFrame(frame_rows), 1, 6)
    assert replay[0]["premature_stop"] is False
    assert replay[0]["executed_steps"] == 1
    assert replay[0]["insufficient_evidence_termination"] is True


def test_matched_operating_points_and_evidence_first_selection():
    points = [
        {
            "controller": "A",
            "operating_id": "low",
            "complete_evidence_at_termination": 0.60,
            "mean_supporting_fact_recall": 0.70,
            "achievable_evidence_preservation": 0.82,
            "premature_stop_rate": 0.20,
            "recoverable_premature_stop_rate": 0.12,
            "avg_retrieval_steps": 3.7,
            "budget_exhaustion_rate": 0.30,
            "rarely_issues_stop": False,
            "worst_condition": {"complete_evidence_at_termination": 0.55},
        },
        {
            "controller": "A",
            "operating_id": "mid",
            "complete_evidence_at_termination": 0.65,
            "mean_supporting_fact_recall": 0.76,
            "achievable_evidence_preservation": 0.90,
            "premature_stop_rate": 0.14,
            "recoverable_premature_stop_rate": 0.08,
            "avg_retrieval_steps": 4.1,
            "budget_exhaustion_rate": 0.40,
            "rarely_issues_stop": False,
            "worst_condition": {"complete_evidence_at_termination": 0.60},
        },
        {
            "controller": "A",
            "operating_id": "fullish",
            "complete_evidence_at_termination": 0.72,
            "mean_supporting_fact_recall": 0.84,
            "achievable_evidence_preservation": 0.99,
            "premature_stop_rate": 0.02,
            "recoverable_premature_stop_rate": 0.01,
            "avg_retrieval_steps": 5.8,
            "budget_exhaustion_rate": 0.90,
            "rarely_issues_stop": True,
            "worst_condition": {"complete_evidence_at_termination": 0.68},
        },
    ]
    evidence = match_evidence_operating_point(points, 0.65, 0.01)
    assert evidence["matched"] is True
    assert evidence["selected"]["operating_id"] == "mid"
    missing = match_evidence_operating_point(points, 0.50, 0.01)
    assert missing["matched"] is False
    cost = match_cost_evidence_point(points, 4.0, 0.10)
    assert cost["matched"] is True
    selected = select_evidence_first_point(points)["selected"]
    assert selected["operating_id"] == "mid"
    preservation = select_preservation_point(points, 0.90)
    assert preservation["feasible"] is True
    assert preservation["selected"]["operating_id"] == "mid"
    infeasible = select_preservation_point(points[:1], 0.95)
    assert infeasible["feasible"] is False


def test_question_grouped_bootstrap_and_monotonic_coverage():
    left = []
    right = []
    for question_id in ("q1", "q2", "q3"):
        for condition in ("normal", "distractor", "ranking_degraded"):
            left.append(
                _attach(
                    _replay(
                        question_id=question_id,
                        condition=condition,
                        flags=[False, True, True],
                        recalls=[0.5, 1.0, 1.0],
                        stop_at=0,
                    )
                )
            )
            right.append(
                _attach(
                    _replay(
                        question_id=question_id,
                        condition=condition,
                        flags=[False, True, True],
                        recalls=[0.5, 1.0, 1.0],
                        stop_at=1,
                    )
                )
            )
    delta = grouped_bootstrap_metric_delta(
        left,
        right,
        "complete_evidence_at_termination",
        iterations=50,
        seed=42,
    )
    assert delta["n_questions"] == 3
    assert delta["delta_b_minus_a"] == 1.0
    frame = pd.DataFrame(
        [
            {
                "question_id": "q1",
                "condition": "normal",
                "step": 0,
                "coverage_ratio": 0.5,
                "evidence_sufficient": False,
            },
            {
                "question_id": "q1",
                "condition": "normal",
                "step": 1,
                "coverage_ratio": 1.0,
                "evidence_sufficient": True,
            },
        ]
    )
    report = verify_coverage_monotonic(frame)
    assert report["monotonic"] is True


def _run_all() -> None:
    tests = [
        test_split_isolation_and_sealed_path_guard,
        test_supporting_fact_recall_and_complete_evidence,
        test_recoverable_identification_and_preservation,
        test_first_stop_and_insufficient_budget_exhaustion,
        test_condition_aggregation_and_fixed_budget,
        test_matched_operating_points_and_evidence_first_selection,
        test_question_grouped_bootstrap_and_monotonic_coverage,
    ]
    for test in tests:
        test()
        print(f"passed {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
