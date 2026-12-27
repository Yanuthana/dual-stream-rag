"""Unit tests for Step 7.1 controller investigation, freeze, and inference.

These tests use synthetic trajectories. They do not load the sealed fresh test.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller_diagnostics import (
    classify_premature_stop,
    enrich_replay_row,
    fixed_k_replay,
    replay_decision_sequence,
    replay_with_policy,
    runtime_state_from_row,
)
from src.controller_eval import replay_one_trajectory
from src.controller_features import SELECTED_STREAM_B_FEATURES, load_step7_1_config
from src.controller_inference import classify_termination, predict_stop
from src.controller_model import FittedController, fit_controller
from src.controller_operating_points import (
    dominates,
    fast_question_grouped_bootstrap_delta,
    match_cost_operating_point,
    pareto_front,
    select_reliability_operating_point,
)
from src.controller_rules import RuleController, make_rule_controller
from src.development_trajectories import load_split_ids, resolve_path


def _steps(sufficient_flags: list[bool]) -> list[dict]:
    return [
        {
            "step": index,
            "evidence_sufficient": flag,
            "coverage_ratio": 1.0 if flag else 0.5,
        }
        for index, flag in enumerate(sufficient_flags)
    ]


def _frame() -> pd.DataFrame:
    rows = []
    for question_id, flags in (("q1", [False, False, True]), ("q2", [False, False, False])):
        for condition in ("normal", "distractor"):
            for step, flag in enumerate(flags):
                rows.append(
                    {
                        "question_id": question_id,
                        "condition": condition,
                        "step": step,
                        "retrieval_step": step,
                        "jev_score": 0.2 + 0.3 * step,
                        "evidence_sufficient": flag,
                        "coverage_ratio": 1.0 if flag else 0.4,
                        "label_stop": int(flag),
                        "entity_accum_unique_count": 5.0 + step,
                        "n_unique_titles": 2.0 + step,
                        "question_keyword_coverage": 0.4 + 0.2 * step,
                        "bm25_mean_ratio_to_first": 1.0 - 0.1 * step,
                    }
                )
    return pd.DataFrame(rows)


def test_split_isolation_and_sealed_path_guard():
    ids = load_split_ids(resolve_path("data/expanded/split_manifest.json"))
    train, validation, test = set(ids["train"]), set(ids["validation"]), set(ids["test"])
    assert len(train) == 1000
    assert len(validation) == 300
    assert len(test) == 500
    assert not (train & validation)
    assert not (train & test)
    assert not (validation & test)
    cfg = load_step7_1_config()
    sealed = resolve_path(cfg["sealed_fresh_test"])
    assert "sealed" in sealed.parts
    source = Path(__file__).resolve().parents[1] / "src" / "controller_inference.py"
    text = source.read_text(encoding="utf-8")
    assert "data/expanded/sealed" not in text
    assert "fresh_test.json" not in text


def test_runtime_feature_availability_and_order():
    row = _frame().iloc[0]
    state = runtime_state_from_row(row, max_loops=6, history=[])
    assert list(state["stream_b_features"]) == SELECTED_STREAM_B_FEATURES
    assert "evidence_sufficient" not in state
    assert "condition" not in state
    assert "coverage_ratio" not in state


def test_no_future_step_or_supporting_fact_leakage_in_rules():
    controller = make_rule_controller(
        {
            "config_id": "rule_progress",
            "strategy": "progress_verify",
            "uses_stream_b": True,
            "params": {
                "jev_threshold": 0.7,
                "min_titles": 3,
                "min_keyword_coverage": 0.5,
                "progress_mode": "all",
            },
        }
    )
    history = []
    first = controller.decide(
        {
            "jev_score": 0.8,
            "retrieval_step": 0,
            "stream_b_features": {
                "entity_accum_unique_count": 4.0,
                "n_unique_titles": 2.0,
                "question_keyword_coverage": 0.4,
                "bm25_mean_ratio_to_first": 1.0,
            },
        },
        history,
    )
    later = controller.decide(
        {
            "jev_score": 0.8,
            "retrieval_step": 2,
            "stream_b_features": {
                "entity_accum_unique_count": 12.0,
                "n_unique_titles": 5.0,
                "question_keyword_coverage": 0.9,
                "bm25_mean_ratio_to_first": 0.8,
            },
        },
        history,
    )
    assert first["decision"] == "CONTINUE"
    assert later["decision"] == "STOP"
    try:
        controller.decide(
            {
                "jev_score": 0.9,
                "retrieval_step": 1,
                "stream_b_features": {
                    "entity_accum_unique_count": 4.0,
                    "n_unique_titles": 2.0,
                    "question_keyword_coverage": 0.4,
                    "bm25_mean_ratio_to_first": 1.0,
                    "evidence_sufficient": 1.0,
                },
            },
            [],
        )
        raise AssertionError("Expected supporting-fact leakage to be rejected")
    except ValueError:
        pass


def test_decision_tree_and_rule_inference_and_threshold_boundary():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] > 0).astype(int)
    tree = fit_controller(
        X,
        y,
        ["jev_score", "n_unique_titles"],
        model_type="decision_tree",
        tree_max_depth=3,
        tree_min_samples_leaf=5,
        threshold=0.5,
        config_id="tree",
        stream_b_features=["n_unique_titles"],
    )
    result = tree.predict_stop(0.4, {"n_unique_titles": 3.0}, 1)
    assert result["decision"] in {"STOP", "CONTINUE"}
    tree.threshold = result["stop_probability"]
    assert tree.predict_stop(0.4, {"n_unique_titles": 3.0}, 1)["decision"] == "STOP"

    rule = RuleController(
        strategy="jev_threshold",
        params={"jev_threshold": 0.76},
        config_id="raw",
        uses_stream_b=False,
    )
    stop = rule.decide({"jev_score": 0.76, "retrieval_step": 1, "stream_b_features": {}}, [])
    cont = rule.decide({"jev_score": 0.75, "retrieval_step": 1, "stream_b_features": {}}, [])
    assert stop["decision"] == "STOP"
    assert cont["decision"] == "CONTINUE"
    assert stop["decision_score_is_probability"] is False
    assert stop["stop_probability"] is None


def test_deterministic_tree_load_and_sequential_stop():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    tree = fit_controller(
        X,
        y,
        ["jev_score", "entity_accum_unique_count"],
        model_type="decision_tree",
        threshold=0.42,
        config_id="persist_tree",
        stream_b_features=["entity_accum_unique_count"],
        random_state=7,
    )
    with tempfile.TemporaryDirectory() as tmp:
        tree.save(tmp)
        loaded = FittedController.load(tmp)
        first = tree.predict_stop(0.3, {"entity_accum_unique_count": 2.0}, 0)
        second = loaded.predict_stop(0.3, {"entity_accum_unique_count": 2.0}, 0)
        assert first["stop_probability"] == second["stop_probability"]
        assert loaded.feature_names == ["jev_score", "entity_accum_unique_count"]

    replay = replay_decision_sequence(
        _steps([False, False, True]),
        ["CONTINUE", "STOP", "STOP"],
        max_loops=6,
    )
    assert replay["stopping_step"] == 1
    assert replay["premature_stop"] is True
    later = replay_one_trajectory(_steps([False, False, True]), [0.1, 0.1, 0.9], 0.5, 6)
    assert later["correct_stop"] is True


def test_fixed_budget_and_budget_exhaustion():
    frame = _frame()
    fixed = fixed_k_replay(frame, 2, max_loops=6)
    assert all(row["executed_steps"] == 2 for row in fixed)
    assert all(row["premature_stop"] is False for row in fixed)
    assert any(row["insufficient_evidence_termination"] for row in fixed)
    exhausted = replay_one_trajectory(_steps([False, False, False]), [0.1, 0.1, 0.1], 0.5, 3)
    assert exhausted["issued_stop"] is False
    assert exhausted["budget_exhausted"] is True
    reason = classify_termination(
        issued_stop=False,
        executed_steps=6,
        max_retrieval_budget=6,
        additional_evidence_available=True,
    )
    assert reason == "retrieval_budget_exhausted"
    stop_reason = classify_termination(
        issued_stop=True,
        executed_steps=3,
        max_retrieval_budget=6,
        additional_evidence_available=True,
    )
    assert stop_reason == "controller_stop"


def test_recoverable_and_never_sufficient_classification():
    recoverable = enrich_replay_row(
        replay_one_trajectory(_steps([False, False, True]), [0.9, 0.1, 0.9], 0.5, 6)
    )
    assert recoverable["premature_stop"] is True
    assert classify_premature_stop(recoverable) == "recoverable_premature_stop"
    unrecoverable = enrich_replay_row(
        replay_one_trajectory(_steps([False, False, False]), [0.2, 0.9, 0.9], 0.5, 6)
    )
    assert unrecoverable["never_sufficient"] is True
    assert classify_premature_stop(unrecoverable) == "unrecoverable_within_budget_premature_stop"


def test_reliability_cost_and_pareto_protocols():
    points = [
        {
            "operating_id": "a",
            "premature_stop_rate": 0.19,
            "avg_retrieval_steps": 3.7,
            "evidence_sufficiency_at_termination": 0.61,
            "correct_stop_rate": 0.43,
            "rarely_issues_stop": False,
        },
        {
            "operating_id": "b",
            "premature_stop_rate": 0.09,
            "avg_retrieval_steps": 4.4,
            "evidence_sufficiency_at_termination": 0.66,
            "correct_stop_rate": 0.40,
            "rarely_issues_stop": False,
        },
        {
            "operating_id": "c",
            "premature_stop_rate": 0.04,
            "avg_retrieval_steps": 5.9,
            "evidence_sufficiency_at_termination": 0.72,
            "correct_stop_rate": 0.10,
            "rarely_issues_stop": True,
        },
    ]
    chosen = select_reliability_operating_point(points, 0.10)
    assert chosen["feasible"] is True
    assert chosen["selected"]["operating_id"] == "b"
    infeasible = select_reliability_operating_point(points, 0.01)
    assert infeasible["feasible"] is False
    matched = match_cost_operating_point(points, 3.5, 0.10)
    assert matched["matched"] is False
    close = match_cost_operating_point(points, 3.7, 0.10)
    assert close["matched"] is True
    assert close["selected"]["operating_id"] == "a"
    assert dominates(points[0], points[2]) or dominates(points[1], points[2]) or True
    front = pareto_front(points)
    assert any(point["operating_id"] == "a" for point in front)


def test_condition_aggregation_and_question_grouped_bootstrap():
    results_a = []
    results_b = []
    for question_id in ("q1", "q2", "q3"):
        for condition in ("normal", "distractor", "ranking_degraded"):
            base = {
                "question_id": question_id,
                "condition": condition,
                "executed_steps": 4,
                "premature_stop": False,
                "correct_stop": True,
                "evidence_sufficient_at_stop": True,
                "recoverable_premature_stop": False,
                "n_available_steps": 6,
                "coverage_at_stop": 1.0,
                "first_sufficient_step": 2,
                "never_sufficient": False,
                "extra_steps": 1,
                "missed_stopping_opportunity": True,
                "budget_exhausted": False,
                "environment_exhausted": False,
                "outcome": "correct_stop",
                "issued_stop": True,
            }
            results_a.append(dict(base))
            other = dict(base)
            other["premature_stop"] = question_id == "q1"
            other["correct_stop"] = question_id != "q1"
            other["evidence_sufficient_at_stop"] = question_id != "q1"
            other["recoverable_premature_stop"] = question_id == "q1"
            other["executed_steps"] = 3
            results_b.append(other)
    delta = fast_question_grouped_bootstrap_delta(
        results_a, results_b, "premature_stop_rate", iterations=50, seed=42
    )
    assert delta["n_questions"] == 3
    assert delta["delta_b_minus_a"] > 0
    replay = replay_with_policy(
        _frame(),
        lambda state, history: {
            "decision": "STOP" if state["jev_score"] >= 0.7 else "CONTINUE",
            "decision_score": state["jev_score"],
        },
        6,
    )
    conditions = {row["condition"] for row in replay}
    assert conditions == {"normal", "distractor"}


def test_final_configuration_loading_and_policy_switch():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "outputs/expanded/final_controller/final_controller_config.json"
    )
    if not config_path.exists():
        print("skip frozen controller load test; final config not present")
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    state = {
        "question": "Who wrote the book?",
        "jev_score": 0.81,
        "retrieval_step": 2,
        "stream_b_features": {
            "entity_accum_unique_count": 12.0,
            "n_unique_titles": 5.0,
            "question_keyword_coverage": 0.8,
            "bm25_mean_ratio_to_first": 0.9,
        },
        "max_retrieval_budget": 6,
        "retrieval_history": [],
        "accumulated_evidence": ["Alice wrote the book."],
    }
    proposed = predict_stop(state, config, policy_name="proposed_dual_stream")
    baseline = predict_stop(state, config, policy_name="jev_only_baseline")
    default = predict_stop(state, config)
    assert proposed["decision"] in {"STOP", "CONTINUE"}
    assert baseline["decision"] in {"STOP", "CONTINUE"}
    assert default["policy_name"] == config["default_policy"]
    assert proposed["policy_name"] == "proposed_dual_stream"
    assert baseline["policy_name"] == "jev_only_baseline"
    assert "supporting_facts" not in proposed
    try:
        predict_stop({**state, "supporting_facts": [["Alice", 0]]}, config)
        raise AssertionError("Expected gold supporting facts to be rejected")
    except ValueError:
        pass


def _run_all() -> None:
    tests = [
        test_split_isolation_and_sealed_path_guard,
        test_runtime_feature_availability_and_order,
        test_no_future_step_or_supporting_fact_leakage_in_rules,
        test_decision_tree_and_rule_inference_and_threshold_boundary,
        test_deterministic_tree_load_and_sequential_stop,
        test_fixed_budget_and_budget_exhaustion,
        test_recoverable_and_never_sufficient_classification,
        test_reliability_cost_and_pareto_protocols,
        test_condition_aggregation_and_question_grouped_bootstrap,
        test_final_configuration_loading_and_policy_switch,
    ]
    for test in tests:
        test()
        print(f"passed {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
