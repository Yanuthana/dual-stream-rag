"""Unit, leakage, and consistency tests for Stream B feature extraction.

These tests use synthetic text. They do not load validation questions, the
sealed fresh test, or gold supporting facts as runtime inputs.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.stream_b_features import (
    STREAM_B_FEATURE_NAMES,
    LinguisticCache,
    StreamBFeatureExtractor,
    extract_trajectory_features,
    find_forbidden_keys,
    jaccard,
    original_bm25_scores,
    runtime_prefix,
)
from src.verifier_history import (
    VERIFIER_HISTORY_FEATURE_NAMES,
    VerifierHistoryExtractor,
    extract_verifier_history,
)


def _extractor() -> StreamBFeatureExtractor:
    return StreamBFeatureExtractor(cache=LinguisticCache())


def _assert_finite_ordered(features: dict[str, float]) -> None:
    assert list(features) == STREAM_B_FEATURE_NAMES
    for name, value in features.items():
        assert isinstance(value, float)
        assert math.isfinite(value), name


def test_entity_extraction_and_deduplication():
    cache = LinguisticCache()
    annotation = cache.annotate("Barack Obama visited Barack Obama in Hawaii.")
    assert "barack obama" in annotation["entity_set"]
    assert annotation["entities"].count("barack obama") == 1


def test_question_entity_coverage_and_missing_entities():
    extractor = _extractor()
    extractor.reset("Who directed the film about Paris?")
    features = extractor.update(
        step=0,
        query="Who directed the film about Paris?",
        new_texts=["Paris is the capital of France."],
        new_sentence_ids=["Paris|||0"],
        bm25_scores=[3.0],
        accumulated_texts=["Paris is the capital of France."],
    )
    _assert_finite_ordered(features)
    if features["question_has_entities"] == 1.0:
        assert 0.0 <= features["question_entity_coverage"] <= 1.0
        assert features["question_entity_coverage"] > 0.0

    extractor.reset("Who wrote it?")
    missing = extractor.update(
        step=0,
        query="Who wrote it?",
        new_texts=["The book was published in 1999."],
        new_sentence_ids=["Book|||0"],
        bm25_scores=[1.0],
        accumulated_texts=["The book was published in 1999."],
    )
    assert missing["question_has_entities"] in {0.0, 1.0}
    if missing["question_has_entities"] == 0.0:
        assert missing["question_entity_coverage"] == 0.0


def test_lexical_novelty_detects_repetition():
    extractor = _extractor()
    extractor.reset("Where is the museum located?")
    first = extractor.update(
        step=0,
        query="Where is the museum located?",
        new_texts=["The museum is located in Paris near the river."],
        new_sentence_ids=["M|||0"],
        bm25_scores=[4.0],
        accumulated_texts=["The museum is located in Paris near the river."],
    )
    second = extractor.update(
        step=1,
        query="Where is the museum located?",
        new_texts=["The museum is located in Paris near the river."],
        new_sentence_ids=["M|||1"],
        bm25_scores=[2.0],
        accumulated_texts=[
            "The museum is located in Paris near the river.",
            "The museum is located in Paris near the river.",
        ],
    )
    assert first["lexical_novelty_mean"] == 1.0
    assert second["lexical_max_similarity_to_previous"] >= 0.99
    assert second["lexical_novelty_mean"] <= 0.01
    assert second["lexical_redundant_sentence_ratio"] == 1.0


def test_redundancy_and_content_word_gain():
    extractor = _extractor()
    extractor.reset("What is the capital of France?")
    extractor.update(
        step=0,
        query="q",
        new_texts=["Paris is the capital of France."],
        new_sentence_ids=["a"],
        bm25_scores=[5.0, 1.0],
        accumulated_texts=["Paris is the capital of France."],
    )
    second = extractor.update(
        step=1,
        query="q",
        new_texts=["Lyon is a city in France with many museums."],
        new_sentence_ids=["b"],
        bm25_scores=[2.0],
        accumulated_texts=[
            "Paris is the capital of France.",
            "Lyon is a city in France with many museums.",
        ],
    )
    assert second["content_word_new_count"] > 0
    assert second["lexical_novelty_mean"] > 0.0


def test_entity_graph_construction():
    extractor = _extractor()
    extractor.reset("Are Paris and Berlin capitals?")
    first = extractor.update(
        step=0,
        query="q",
        new_texts=["Paris is the capital of France."],
        new_sentence_ids=["a"],
        bm25_scores=[3.0],
        accumulated_texts=["Paris is the capital of France."],
    )
    second = extractor.update(
        step=1,
        query="q",
        new_texts=["Berlin is the capital of Germany."],
        new_sentence_ids=["b"],
        bm25_scores=[2.5],
        accumulated_texts=[
            "Paris is the capital of France.",
            "Berlin is the capital of Germany.",
        ],
    )
    third = extractor.update(
        step=2,
        query="q",
        new_texts=["The treaty between Paris and Berlin was signed in 1963."],
        new_sentence_ids=["c"],
        bm25_scores=[2.0],
        accumulated_texts=[
            "Paris is the capital of France.",
            "Berlin is the capital of Germany.",
            "The treaty between Paris and Berlin was signed in 1963.",
        ],
    )
    assert first["entity_graph_component_count"] >= 1
    assert second["entity_graph_component_count"] >= first["entity_graph_component_count"]
    assert third["entity_new_bridge_count"] >= 1


def test_original_bm25_statistics_ignore_ranking_scores():
    step = {
        "bm25_scores": [10.0, 2.0, 1.0],
        "original_bm25_scores": [10.0, 2.0, 1.0],
        "ranking_scores": [0.1, 0.9, 0.8],
    }
    assert original_bm25_scores(step) == [10.0, 2.0, 1.0]
    extractor = _extractor()
    extractor.reset("Question")
    features = extractor.update(
        step=0,
        query="Question",
        new_texts=["Alpha.", "Beta.", "Gamma."],
        new_sentence_ids=["a", "b", "c"],
        bm25_scores=original_bm25_scores(step),
        accumulated_texts=["Alpha.", "Beta.", "Gamma."],
    )
    assert abs(features["bm25_top_margin"] - 0.8) < 1e-9
    assert features["bm25_max"] == 10.0
    assert features["bm25_spread"] == 9.0


def test_missing_retrieval_scores():
    extractor = _extractor()
    extractor.reset("Question")
    features = extractor.update(
        step=0,
        query="Question",
        new_texts=["Some evidence."],
        new_sentence_ids=["a"],
        bm25_scores=[],
        accumulated_texts=["Some evidence."],
    )
    assert features["bm25_mean"] == 0.0
    assert features["bm25_top_margin"] == 0.0


def test_rolling_features_and_first_step_handling():
    extractor = _extractor()
    extractor.reset("Who founded the company?")
    first = extractor.update(
        step=0,
        query="q",
        new_texts=["Alice founded the company in Paris."],
        new_sentence_ids=["a"],
        bm25_scores=[4.0, 1.0],
        accumulated_texts=["Alice founded the company in Paris."],
    )
    assert first["entity_overlap_new_vs_previous"] == 0.0
    assert first["entity_repeat_consecutive_ratio"] == 0.0
    assert first["lexical_max_similarity_to_previous"] == 0.0
    assert first["bm25_mean_delta"] == 0.0
    assert first["entity_new_count_delta"] == 0.0
    assert first["lexical_novelty_delta"] == 0.0
    assert first["rolling_mean_entity_new_count"] == first["entity_new_count"]
    second = extractor.update(
        step=1,
        query="q",
        new_texts=["The company later opened an office in Berlin."],
        new_sentence_ids=["b"],
        bm25_scores=[2.0, 1.0],
        accumulated_texts=[
            "Alice founded the company in Paris.",
            "The company later opened an office in Berlin.",
        ],
    )
    assert second["rolling_mean_lexical_novelty"] == (
        first["lexical_novelty_mean"] + second["lexical_novelty_mean"]
    ) / 2.0


def test_empty_evidence_is_safe():
    extractor = _extractor()
    extractor.reset("What happened?")
    features = extractor.update(
        step=0,
        query="What happened?",
        new_texts=[],
        new_sentence_ids=[],
        bm25_scores=[],
        accumulated_texts=[],
    )
    _assert_finite_ordered(features)
    assert features["entity_new_count"] == 0.0
    assert features["lexical_novelty_mean"] == 0.0


def test_feature_ordering_and_determinism():
    texts = [
        ["Marie Curie worked in Paris."],
        ["She won the Nobel Prize in Physics."],
    ]
    runs = []
    for _ in range(2):
        extractor = _extractor()
        extractor.reset("Who won the Nobel Prize?")
        rows = []
        accumulated = []
        for step, new_texts in enumerate(texts):
            accumulated.extend(new_texts)
            rows.append(
                extractor.update(
                    step=step,
                    query="q",
                    new_texts=new_texts,
                    new_sentence_ids=[f"s{step}"],
                    bm25_scores=[3.0 - step],
                    accumulated_texts=list(accumulated),
                )
            )
        runs.append(rows)
    assert runs[0] == runs[1]
    _assert_finite_ordered(runs[0][0])


def _synthetic_trajectory() -> dict:
    return {
        "question_id": "synthetic",
        "split": "train",
        "condition": "normal",
        "runtime": {
            "question": "Did Alice visit Paris?",
            "question_type": "comparison",
            "steps": [
                {
                    "step": 0,
                    "query": "Did Alice visit Paris?",
                    "retrieved_document_texts": ["Alice visited Paris in 2010."],
                    "retrieved_sentence_ids": ["A|||0"],
                    "newly_added_sentence_ids": ["A|||0"],
                    "accumulated_sentences": [{"text": "Alice visited Paris in 2010."}],
                    "accumulated_evidence": "Alice visited Paris in 2010.",
                    "bm25_scores": [4.0],
                    "original_bm25_scores": [4.0],
                    "ranking_scores": [0.2],
                },
                {
                    "step": 1,
                    "query": "Did Alice visit Paris? Alice",
                    "retrieved_document_texts": ["Paris is the capital of France."],
                    "retrieved_sentence_ids": ["P|||0"],
                    "newly_added_sentence_ids": ["P|||0"],
                    "accumulated_sentences": [
                        {"text": "Alice visited Paris in 2010."},
                        {"text": "Paris is the capital of France."},
                    ],
                    "accumulated_evidence": "Alice visited Paris in 2010. Paris is the capital of France.",
                    "bm25_scores": [3.0],
                    "original_bm25_scores": [3.0],
                    "ranking_scores": [0.9],
                },
            ],
        },
        "supervision": {
            "answer": "yes",
            "supporting_facts": [["A", 0]],
        },
    }


def test_prefix_equals_full_trajectory_features():
    trajectory = _synthetic_trajectory()
    full = extract_trajectory_features(trajectory)
    for step_index in range(len(trajectory["runtime"]["steps"])):
        prefix = runtime_prefix(trajectory, step_index)
        extractor = _extractor()
        prefix_rows = extractor.extract_runtime_steps(prefix)
        assert prefix_rows[step_index] == full[step_index]["stream_b"]


def test_future_information_does_not_change_earlier_features():
    trajectory = _synthetic_trajectory()
    first = extract_trajectory_features(trajectory)[0]["stream_b"]
    trajectory["runtime"]["steps"].append(
        {
            "step": 2,
            "query": "future",
            "retrieved_document_texts": ["A later sentence about Berlin."],
            "retrieved_sentence_ids": ["B|||0"],
            "newly_added_sentence_ids": ["B|||0"],
            "accumulated_sentences": [
                {"text": "Alice visited Paris in 2010."},
                {"text": "Paris is the capital of France."},
                {"text": "A later sentence about Berlin."},
            ],
            "accumulated_evidence": "later",
            "bm25_scores": [1.0],
        }
    )
    again = extract_trajectory_features(trajectory)[0]["stream_b"]
    assert first == again


def test_gold_and_condition_fields_are_excluded_from_runtime_prefix():
    trajectory = _synthetic_trajectory()
    prefix = runtime_prefix(trajectory, 1)
    assert find_forbidden_keys(prefix) == []
    assert "supervision" not in prefix
    assert "condition" not in prefix
    assert "question_type" not in prefix
    extractor = _extractor()
    try:
        extractor.extract_runtime_steps(trajectory["runtime"])
    except ValueError as exc:
        assert "forbidden" in str(exc)
        return
    raise AssertionError("gold or condition fields were accepted as runtime input")


def test_verifier_history_is_separate_and_first_step_safe():
    rows = extract_verifier_history([0.2, 0.5, 0.4])
    assert list(rows[0]) == VERIFIER_HISTORY_FEATURE_NAMES
    assert rows[0]["verifier_has_previous"] == 0.0
    assert rows[0]["verifier_prev_score"] == 0.0
    assert rows[0]["verifier_score_delta"] == 0.0
    assert rows[1]["verifier_prev_score"] == 0.2
    assert abs(rows[1]["verifier_score_delta"] - 0.3) < 1e-12
    assert rows[2]["verifier_max_so_far"] == 0.5
    extractor = VerifierHistoryExtractor()
    extractor.reset()
    live = extractor.update(0, 0.2)
    assert live == rows[0]
    stream_b = set(STREAM_B_FEATURE_NAMES)
    assert stream_b.isdisjoint(VERIFIER_HISTORY_FEATURE_NAMES)


def test_jaccard_empty_sets():
    assert jaccard(set(), set()) == 0.0
    assert jaccard({"a"}, {"a"}) == 1.0


if __name__ == "__main__":
    tests = [
        test_entity_extraction_and_deduplication,
        test_question_entity_coverage_and_missing_entities,
        test_lexical_novelty_detects_repetition,
        test_redundancy_and_content_word_gain,
        test_entity_graph_construction,
        test_original_bm25_statistics_ignore_ranking_scores,
        test_missing_retrieval_scores,
        test_rolling_features_and_first_step_handling,
        test_empty_evidence_is_safe,
        test_feature_ordering_and_determinism,
        test_prefix_equals_full_trajectory_features,
        test_future_information_does_not_change_earlier_features,
        test_gold_and_condition_fields_are_excluded_from_runtime_prefix,
        test_verifier_history_is_separate_and_first_step_safe,
        test_jaccard_empty_sets,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except Exception as exc:
            print(f"  FAIL  {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        sys.exit(1)
