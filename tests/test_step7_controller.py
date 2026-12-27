"""Unit tests for Step 7 controller training, inference, and sequential evaluation.

These tests use synthetic trajectories. They do not load the sealed fresh test.
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.controller_dataset import (
    nested_question_subsets,
    question_equal_weights,
    subset_frame,
)
from src.controller_eval import (
    aggregate_trajectory_metrics,
    evaluate_by_condition,
    replay_one_trajectory,
    select_threshold,
)
from src.controller_features import (
    SELECTED_STREAM_B_FEATURES,
    ControllerStreamBExtractor,
    extract_selected_trajectory_features,
    project_stream_b_features,
    reject_forbidden_controller_inputs,
)
from src.controller_model import FittedController, TrainingOnlyPreprocessor, fit_controller
from src.development_trajectories import load_split_ids, resolve_path
from src.stream_b_full_features import STREAM_B_FULL_FEATURE_NAMES


def _steps(sufficient_flags: list[bool]) -> list[dict]:
    return [
        {
            "step": index,
            "evidence_sufficient": flag,
            "coverage_ratio": 1.0 if flag else 0.5,
        }
        for index, flag in enumerate(sufficient_flags)
    ]


def test_split_isolation_from_manifest():
    manifest = resolve_path("data/expanded/split_manifest.json")
    ids = load_split_ids(manifest)
    train, validation, test = set(ids["train"]), set(ids["validation"]), set(ids["test"])
    assert len(train) == 1000
    assert len(validation) == 300
    assert len(test) == 500
    assert not (train & validation)
    assert not (train & test)
    assert not (validation & test)


def test_feature_schema_and_order():
    full = {name: float(index) for index, name in enumerate(STREAM_B_FULL_FEATURE_NAMES)}
    projected = project_stream_b_features(full, SELECTED_STREAM_B_FEATURES)
    assert list(projected) == SELECTED_STREAM_B_FEATURES
    extractor = ControllerStreamBExtractor()
    extractor.reset("Who directed the film about Paris?")
    features = extractor.update(
        step=0,
        query="Who directed the film about Paris?",
        new_texts=["Paris is the capital of France."],
        new_sentence_ids=["Paris|||0"],
        new_titles=["Paris"],
        bm25_scores=[4.0, 2.0, 1.0],
        accumulated_texts=["Paris is the capital of France."],
        accumulated_sentence_ids=["Paris|||0"],
        accumulated_titles=["Paris"],
        remaining_unseen_sentences=12,
    )
    assert list(features) == SELECTED_STREAM_B_FEATURES
    for value in features.values():
        assert math.isfinite(value)


def test_training_only_preprocessing():
    train = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, np.nan]], dtype=float)
    val = np.array([[100.0, 100.0]], dtype=float)
    prep = TrainingOnlyPreprocessor(scale=True)
    prep.fit(train, ["a", "b"])
    train_median_b = float(np.nanmedian(train[:, 1]))
    assert prep.imputer.statistics_[1] == train_median_b
    transformed_val = prep.transform(val)
    # Validation values must not affect the fitted scaler mean.
    assert prep.scaler.mean_[0] == float(np.mean(train[:, 0]))
    assert transformed_val.shape == (1, 2)


def test_no_future_or_label_leakage_in_features():
    extractor = ControllerStreamBExtractor()
    runtime = {
        "question": "Who wrote the book?",
        "steps": [
            {
                "step": 0,
                "query": "Who wrote the book?",
                "retrieved_document_texts": ["Alice wrote the book."],
                "retrieved_document_titles": ["Alice"],
                "retrieved_sentence_ids": ["Alice|||0"],
                "newly_added_sentence_ids": ["Alice|||0"],
                "accumulated_sentences": [
                    {"text": "Alice wrote the book.", "title": "Alice"}
                ],
                "accumulated_evidence": "Alice wrote the book.",
                "accumulated_sentence_ids": ["Alice|||0"],
                "accumulated_document_titles": ["Alice"],
                "bm25_scores": [3.0],
                "original_bm25_scores": [3.0],
                "remaining_sentences_after_step": 4,
            },
            {
                "step": 1,
                "query": "Who wrote the book? Alice",
                "retrieved_document_texts": ["The book was published in 1999."],
                "retrieved_document_titles": ["Book"],
                "retrieved_sentence_ids": ["Book|||0"],
                "newly_added_sentence_ids": ["Book|||0"],
                "accumulated_sentences": [
                    {"text": "Alice wrote the book.", "title": "Alice"},
                    {"text": "The book was published in 1999.", "title": "Book"},
                ],
                "accumulated_evidence": "Alice wrote the book. The book was published in 1999.",
                "accumulated_sentence_ids": ["Alice|||0", "Book|||0"],
                "accumulated_document_titles": ["Alice", "Book"],
                "bm25_scores": [2.0],
                "original_bm25_scores": [2.0],
                "remaining_sentences_after_step": 3,
            },
        ],
    }
    prefix = {"question": runtime["question"], "steps": runtime["steps"][:1]}
    first = extractor.extract_runtime_steps(prefix)[0]
    extractor.reset(runtime["question"])
    full = extractor.extract_runtime_steps(runtime)
    assert first == full[0]
    try:
        reject_forbidden_controller_inputs({"evidence_sufficient": 1.0})
        raise AssertionError("Expected forbidden label input to be rejected")
    except ValueError:
        pass
    selected = extract_selected_trajectory_features(
        {
            "runtime": runtime,
            "supervision": {"supporting_facts": [["Alice", 0]], "answer": "Alice"},
        }
    )
    assert selected[0] == first


def test_runtime_view_ignores_supervision_block():
    trajectory = {
        "runtime": {
            "question": "Who wrote the book?",
            "steps": [
                {
                    "step": 0,
                    "query": "Who wrote the book?",
                    "retrieved_document_texts": ["Alice wrote the book."],
                    "retrieved_document_titles": ["Alice"],
                    "retrieved_sentence_ids": ["Alice|||0"],
                    "newly_added_sentence_ids": ["Alice|||0"],
                    "accumulated_sentences": [
                        {"text": "Alice wrote the book.", "title": "Alice"}
                    ],
                    "accumulated_evidence": "Alice wrote the book.",
                    "accumulated_sentence_ids": ["Alice|||0"],
                    "accumulated_document_titles": ["Alice"],
                    "bm25_scores": [3.0],
                    "original_bm25_scores": [3.0],
                    "remaining_sentences_after_step": 4,
                }
            ],
        },
        "supervision": {
            "answer": "Alice",
            "supporting_facts": [["Alice", 0]],
        },
    }
    features = extract_selected_trajectory_features(trajectory)
    assert len(features) == 1
    assert "answer" not in features[0]
    assert "supporting_facts" not in features[0]


def test_probability_range_and_threshold_boundary():
    rng = np.random.RandomState(0)
    X = rng.normal(size=(40, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    controller = fit_controller(
        X,
        y,
        ["jev_score", "entity_accum_unique_count"],
        threshold=0.5,
        config_id="test",
        stream_b_features=["entity_accum_unique_count"],
    )
    result = controller.predict_stop(0.4, {"entity_accum_unique_count": 3.0}, 1)
    assert 0.0 <= result["stop_probability"] <= 1.0
    controller.threshold = result["stop_probability"]
    at_boundary = controller.predict_stop(0.4, {"entity_accum_unique_count": 3.0}, 1)
    assert at_boundary["decision"] == "STOP"
    controller.threshold = min(1.0, result["stop_probability"] + 1e-6)
    below = controller.predict_stop(0.4, {"entity_accum_unique_count": 3.0}, 1)
    if controller.threshold > result["stop_probability"]:
        assert below["decision"] == "CONTINUE"


def test_deterministic_save_and_load():
    rng = np.random.RandomState(1)
    X = rng.normal(size=(30, 2))
    y = (X[:, 0] > 0).astype(int)
    controller = fit_controller(
        X,
        y,
        ["jev_score", "n_unique_titles"],
        threshold=0.42,
        config_id="persist",
        stream_b_features=["n_unique_titles"],
        random_state=7,
    )
    with tempfile.TemporaryDirectory() as tmp:
        controller.save(tmp)
        loaded = FittedController.load(tmp)
        first = controller.predict_stop(0.3, {"n_unique_titles": 2.0}, 0)
        second = loaded.predict_stop(0.3, {"n_unique_titles": 2.0}, 0)
        assert first["stop_probability"] == second["stop_probability"]
        assert first["decision"] == second["decision"]
        assert loaded.threshold == 0.42
        assert loaded.feature_names == ["jev_score", "n_unique_titles"]


def test_sequential_first_stop_and_budget_exhaustion():
    steps = _steps([False, False, True, True])
    premature = replay_one_trajectory(steps, [0.9, 0.1, 0.9, 0.9], 0.5, max_loops=6)
    assert premature["stopping_step"] == 0
    assert premature["premature_stop"] is True
    later_correct = replay_one_trajectory(steps, [0.1, 0.1, 0.8, 0.9], 0.5, max_loops=6)
    assert later_correct["stopping_step"] == 2
    assert later_correct["correct_stop"] is True
    exhausted = replay_one_trajectory(steps, [0.1, 0.1, 0.1, 0.1], 0.5, max_loops=4)
    assert exhausted["issued_stop"] is False
    assert exhausted["stopping_step"] == 3
    assert exhausted["budget_exhausted"] is True
    assert exhausted["evidence_sufficient_at_stop"] is True


def test_never_sufficient_trajectory():
    steps = _steps([False, False, False])
    stopped = replay_one_trajectory(steps, [0.2, 0.8, 0.9], 0.5, max_loops=6)
    assert stopped["never_sufficient"] is True
    assert stopped["premature_stop"] is True
    continued = replay_one_trajectory(steps, [0.1, 0.1, 0.1], 0.5, max_loops=3)
    assert continued["never_sufficient"] is True
    assert continued["premature_stop"] is False
    assert continued["budget_exhausted"] is True
    summary = aggregate_trajectory_metrics(
        [
            {
                **continued,
                "question_id": "q1",
                "condition": "normal",
                "n_available_steps": 3,
            }
        ]
    )
    assert summary["never_sufficient_n"] == 1
    assert summary["premature_stop_denominator"] == 1


def test_condition_aggregation_and_nested_subsets():
    rows = []
    for condition, premature in [("normal", False), ("distractor", True)]:
        replay = replay_one_trajectory(
            _steps([False, True]),
            [0.9, 0.9] if premature else [0.1, 0.9],
            0.5,
            max_loops=6,
        )
        replay["question_id"] = "q1"
        replay["condition"] = condition
        replay["n_available_steps"] = 2
        rows.append(replay)
    summary = evaluate_by_condition(rows)
    assert summary["by_condition"]["normal"]["premature_stop_rate"] == 0.0
    assert summary["by_condition"]["distractor"]["premature_stop_rate"] == 1.0
    assert summary["aggregate"]["n_trajectories"] == 2
    assert summary["aggregate"]["n_questions"] == 1

    ids = [f"q{i}" for i in range(10)]
    subsets = nested_question_subsets(ids, [2, 5, 10], seed=42)
    assert subsets[2] == subsets[5][:2]
    assert subsets[5] == subsets[10][:5]
    frame = pd.DataFrame(
        {
            "question_id": [qid for qid in ids for _ in range(2)],
            "label_stop": [0, 1] * len(ids),
        }
    )
    subset = subset_frame(frame, subsets[2])
    assert set(subset["question_id"]) == set(subsets[2])
    assert len(subset) == 4


def test_threshold_selection_uses_sequential_outcomes():
    frame = pd.DataFrame(
        {
            "question_id": ["q1", "q1", "q2", "q2"],
            "condition": ["normal", "normal", "normal", "normal"],
            "step": [0, 1, 0, 1],
            "evidence_sufficient": [False, True, False, True],
            "coverage_ratio": [0.5, 1.0, 0.5, 1.0],
            "jev_score": [0.2, 0.8, 0.2, 0.8],
            "label_stop": [0, 1, 0, 1],
        }
    )
    probabilities = np.array([0.4, 0.6, 0.4, 0.6])
    selection = select_threshold(
        frame,
        probabilities,
        [0.3, 0.5, 0.7],
        max_premature_stop_rate=0.0,
        max_loops=6,
    )
    # Threshold 0.3 stops immediately and is premature; 0.5 stops at the sufficient step.
    assert selection["selected_threshold"] == 0.5
    assert selection["constraint_met"] is True


def test_saved_selected_controller_loads_in_fresh_process():
    model_dir = Path(__file__).resolve().parents[1] / "outputs/expanded/step7_controller/models/selected_development"
    if not model_dir.exists():
        print("skip saved-controller load test; selected model not present")
        return
    from src.controller_model import FittedController, predict_stop

    controller = FittedController.load(model_dir)
    direct = controller.predict_stop(0.8, {}, 2)
    loaded = predict_stop(0.8, {}, 2, model_dir=model_dir)
    assert direct["stop_probability"] == loaded["stop_probability"]
    assert direct["decision"] == loaded["decision"]
    assert loaded["threshold"] == controller.threshold
    assert 0.0 <= loaded["stop_probability"] <= 1.0
    # Threshold boundary: probability equal to the threshold must STOP.
    controller.threshold = direct["stop_probability"]
    assert controller.predict_stop(0.8, {}, 2)["decision"] == "STOP"


def test_question_equal_weights_downweight_long_questions():
    frame = pd.DataFrame({"question_id": ["a", "a", "a", "b"]})
    weights = question_equal_weights(frame)
    assert abs(weights[:3].sum() - weights[3]) < 1e-12


def _run_all() -> None:
    tests = [
        test_split_isolation_from_manifest,
        test_feature_schema_and_order,
        test_training_only_preprocessing,
        test_no_future_or_label_leakage_in_features,
        test_runtime_view_ignores_supervision_block,
        test_probability_range_and_threshold_boundary,
        test_deterministic_save_and_load,
        test_sequential_first_stop_and_budget_exhaustion,
        test_never_sufficient_trajectory,
        test_condition_aggregation_and_nested_subsets,
        test_threshold_selection_uses_sequential_outcomes,
        test_saved_selected_controller_loads_in_fresh_process,
        test_question_equal_weights_downweight_long_questions,
    ]
    for test in tests:
        test()
        print(f"passed {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
