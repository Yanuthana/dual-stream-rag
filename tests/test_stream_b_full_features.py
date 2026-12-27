"""Unit and leakage tests for the Step 6 Stream B candidate extractor.

These tests use synthetic text. They do not load validation questions, the
sealed fresh test, or gold supporting facts as runtime inputs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stream_b_full_features import (
    STREAM_B_FULL_FEATURE_NAMES,
    FullStreamBFeatureExtractor,
    extract_trajectory_features,
    runtime_view,
    tfidf_novelty_against_previous,
)
from src.stream_b_features import LinguisticCache, find_forbidden_keys


def _extractor() -> FullStreamBFeatureExtractor:
    return FullStreamBFeatureExtractor(cache=LinguisticCache())


def _assert_finite_ordered(features: dict[str, float]) -> None:
    assert list(features) == STREAM_B_FULL_FEATURE_NAMES
    for name, value in features.items():
        assert isinstance(value, float)
        assert math.isfinite(value), name


def test_first_step_has_no_previous_overlap():
    extractor = _extractor()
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
    _assert_finite_ordered(features)
    assert features["retrieval_step"] == 0.0
    assert features["entity_overlap_consecutive"] == 0.0
    assert features["tfidf_max_similarity_to_previous"] == 0.0
    assert features["tfidf_novelty_mean"] == 1.0
    assert features["bm25_max_delta"] == 0.0
    assert features["query_changed"] == 0.0
    assert features["previously_seen_sentence_ratio"] == 0.0


def test_second_step_detects_repeated_title_and_new_entity():
    extractor = _extractor()
    extractor.reset("Who directed the film about Paris?")
    extractor.update(
        step=0,
        query="Who directed the film about Paris?",
        new_texts=["Paris is the capital of France."],
        new_sentence_ids=["Paris|||0"],
        new_titles=["Paris"],
        bm25_scores=[5.0, 3.0, 1.0],
        accumulated_texts=["Paris is the capital of France."],
        accumulated_sentence_ids=["Paris|||0"],
        accumulated_titles=["Paris"],
    )
    features = extractor.update(
        step=1,
        query="Who directed the film about Paris? Paris France",
        new_texts=["Christopher Nolan filmed a scene in Paris."],
        new_sentence_ids=["Paris|||1"],
        new_titles=["Paris"],
        bm25_scores=[4.0, 2.5, 1.0],
        accumulated_texts=[
            "Paris is the capital of France.",
            "Christopher Nolan filmed a scene in Paris.",
        ],
        accumulated_sentence_ids=["Paris|||0", "Paris|||1"],
        accumulated_titles=["Paris", "Paris"],
    )
    _assert_finite_ordered(features)
    assert features["query_changed"] == 1.0
    assert features["previously_seen_title_ratio"] == 1.0
    assert features["n_new_titles"] == 0.0
    assert features["n_new_sentences"] == 1.0
    assert features["sentence_bridge_count"] >= 1.0
    assert features["question_entity_coverage"] == 1.0


def test_tfidf_novelty_drops_for_repeated_text():
    similarity, novelty = tfidf_novelty_against_previous(
        ["Paris is the capital of France."],
        ["Paris is the capital of France."],
    )
    assert similarity > 0.99
    assert novelty < 0.01


def test_runtime_view_strips_supervision_and_condition():
    trajectory = {
        "question_id": "q1",
        "split": "train",
        "condition": "normal",
        "runtime": {
            "question": "Who wrote Hamlet?",
            "question_type": "bridge",
            "steps": [
                {
                    "step": 0,
                    "query": "Who wrote Hamlet?",
                    "retrieved_document_texts": ["Hamlet is a tragedy by William Shakespeare."],
                    "retrieved_document_titles": ["Hamlet"],
                    "retrieved_sentence_ids": ["Hamlet|||0"],
                    "newly_added_sentence_ids": ["Hamlet|||0"],
                    "accumulated_sentences": [
                        {
                            "text": "Hamlet is a tragedy by William Shakespeare.",
                            "title": "Hamlet",
                            "sentence_id": "Hamlet|||0",
                        }
                    ],
                    "accumulated_evidence": "Hamlet is a tragedy by William Shakespeare.",
                    "accumulated_sentence_ids": ["Hamlet|||0"],
                    "accumulated_document_titles": ["Hamlet"],
                    "bm25_scores": [3.2],
                    "original_bm25_scores": [3.2],
                    "ranking_scores": [9.9],
                    "remaining_sentences_after_step": 8,
                }
            ],
        },
        "supervision": {
            "answer": "William Shakespeare",
            "supporting_facts": [["Hamlet", 0]],
        },
    }
    view = runtime_view(trajectory)
    assert find_forbidden_keys(view) == []
    features = extract_trajectory_features(trajectory, _extractor())
    assert len(features) == 1
    _assert_finite_ordered(features[0])


def test_prefix_features_do_not_use_future_steps():
    trajectory = {
        "runtime": {
            "question": "Who wrote Hamlet?",
            "steps": [
                {
                    "step": 0,
                    "query": "Who wrote Hamlet?",
                    "retrieved_document_texts": ["Hamlet is a tragedy."],
                    "retrieved_document_titles": ["Hamlet"],
                    "retrieved_sentence_ids": ["Hamlet|||0"],
                    "accumulated_sentences": [{"text": "Hamlet is a tragedy.", "title": "Hamlet"}],
                    "accumulated_evidence": "Hamlet is a tragedy.",
                    "accumulated_sentence_ids": ["Hamlet|||0"],
                    "accumulated_document_titles": ["Hamlet"],
                    "original_bm25_scores": [3.0, 1.0],
                    "remaining_sentences_after_step": 5,
                },
                {
                    "step": 1,
                    "query": "Who wrote Hamlet? Hamlet",
                    "retrieved_document_texts": ["William Shakespeare wrote Hamlet."],
                    "retrieved_document_titles": ["Hamlet"],
                    "retrieved_sentence_ids": ["Hamlet|||1"],
                    "accumulated_sentences": [
                        {"text": "Hamlet is a tragedy.", "title": "Hamlet"},
                        {"text": "William Shakespeare wrote Hamlet.", "title": "Hamlet"},
                    ],
                    "accumulated_evidence": "Hamlet is a tragedy. William Shakespeare wrote Hamlet.",
                    "accumulated_sentence_ids": ["Hamlet|||0", "Hamlet|||1"],
                    "accumulated_document_titles": ["Hamlet", "Hamlet"],
                    "original_bm25_scores": [2.0, 1.0],
                    "remaining_sentences_after_step": 4,
                },
            ],
        }
    }
    full = extract_trajectory_features(trajectory, _extractor())
    prefix = {
        "runtime": {
            "question": trajectory["runtime"]["question"],
            "steps": trajectory["runtime"]["steps"][:1],
        }
    }
    prefix_features = extract_trajectory_features(prefix, _extractor())
    assert prefix_features[0] == full[0]
    mutated = {
        "runtime": {
            "question": trajectory["runtime"]["question"],
            "steps": [
                trajectory["runtime"]["steps"][0],
                {
                    **trajectory["runtime"]["steps"][1],
                    "retrieved_document_texts": ["Completely unrelated future sentence about Mars."],
                    "original_bm25_scores": [99.0, 98.0],
                },
            ],
        }
    }
    mutated_features = extract_trajectory_features(mutated, _extractor())
    assert mutated_features[0] == full[0]


def test_incremental_order_is_required():
    extractor = _extractor()
    extractor.reset("Question")
    try:
        extractor.update(
            step=1,
            query="Question",
            new_texts=["Text"],
            bm25_scores=[1.0],
            accumulated_texts=["Text"],
        )
    except ValueError:
        return
    raise AssertionError("Expected incremental step order to be enforced.")


def _run_all() -> None:
    tests = [
        test_first_step_has_no_previous_overlap,
        test_second_step_detects_repeated_title_and_new_entity,
        test_tfidf_novelty_drops_for_repeated_text,
        test_runtime_view_strips_supervision_and_condition,
        test_prefix_features_do_not_use_future_steps,
        test_incremental_order_is_required,
    ]
    for test in tests:
        test()
        print(f"passed {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    _run_all()
