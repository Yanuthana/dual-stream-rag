"""test_features.py — Unit tests for Stream B trajectory feature extraction.

All tests use synthetic trajectories, NOT real HotpotQA data.
spaCy is optional: tests that require it are skipped if the model is absent.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.trajectory_features import (
    extract_step_features,
    TrajectoryFeatureExtractor,
    build_feature_vector,
    FEATURE_NAMES,
)


# ---------------------------------------------------------------------------
# Synthetic trajectory helpers
# ---------------------------------------------------------------------------

def make_step(
    step: int,
    texts: list[str],
    doc_ids: list[str],
    scores: list[float],
) -> dict:
    """Create a minimal synthetic step dict."""
    return {
        "step": step,
        "retrieved_texts": texts,
        "retrieved_doc_ids": doc_ids,
        "bm25_scores": scores,
        "accumulated_doc_ids": doc_ids,
        "accumulated_evidence": " ".join(texts),
    }


# ---------------------------------------------------------------------------
# Feature: F2 — Document overlap (does not require spaCy)
# ---------------------------------------------------------------------------

def test_doc_overlap_zero_first_step():
    """First step has no history → overlap = 0."""
    feats = extract_step_features(
        step=0,
        current_texts=["Some text."],
        current_doc_ids=["doc_A|||0"],
        current_scores=[1.0],
        history_doc_ids=set(),
        history_entities=set(),
        prev_entity_counts=[],
    )
    assert feats["doc_overlap_ratio"] == 0.0
    assert feats["new_doc_count"] == 1.0


def test_doc_overlap_full_repeat():
    """All docs already seen → overlap = 1.0, new_doc_count = 0."""
    feats = extract_step_features(
        step=1,
        current_texts=["Text A."],
        current_doc_ids=["doc_A|||0"],
        current_scores=[1.0],
        history_doc_ids={"doc_A|||0"},
        history_entities=set(),
        prev_entity_counts=[5.0],
    )
    assert feats["doc_overlap_ratio"] == 1.0
    assert feats["new_doc_count"] == 0.0


def test_doc_overlap_partial():
    """One of two docs is repeated → overlap = 0.5."""
    feats = extract_step_features(
        step=2,
        current_texts=["Text A.", "Text B."],
        current_doc_ids=["doc_A|||0", "doc_B|||0"],
        current_scores=[1.5, 0.5],
        history_doc_ids={"doc_A|||0"},
        history_entities=set(),
        prev_entity_counts=[3.0, 1.0],
    )
    assert feats["doc_overlap_ratio"] == 0.5
    assert feats["new_doc_count"] == 1.0


# ---------------------------------------------------------------------------
# Feature: F3 — BM25 score margin
# ---------------------------------------------------------------------------

def test_score_margin_single_doc():
    """Only one doc → margin = 0."""
    feats = extract_step_features(
        step=0,
        current_texts=["Text."],
        current_doc_ids=["doc_A|||0"],
        current_scores=[5.0],
        history_doc_ids=set(),
        history_entities=set(),
        prev_entity_counts=[],
    )
    assert feats["score_margin"] == 0.0


def test_score_margin_two_equal_scores():
    """Equal scores → margin = 0."""
    feats = extract_step_features(
        step=0,
        current_texts=["T1.", "T2."],
        current_doc_ids=["a", "b"],
        current_scores=[3.0, 3.0],
        history_doc_ids=set(),
        history_entities=set(),
        prev_entity_counts=[],
    )
    assert feats["score_margin"] == 0.0


def test_score_margin_spread():
    """Top-1 much higher → positive margin."""
    feats = extract_step_features(
        step=0,
        current_texts=["T1.", "T2.", "T3."],
        current_doc_ids=["a", "b", "c"],
        current_scores=[10.0, 2.0, 1.0],
        history_doc_ids=set(),
        history_entities=set(),
        prev_entity_counts=[],
    )
    # top1=10, median of [10,2,1] sorted=[10,2,1] → index 1 → median=2
    # margin = (10-2)/10 = 0.8
    assert abs(feats["score_margin"] - 0.8) < 1e-6


# ---------------------------------------------------------------------------
# Feature: F4 — Saturation flag
# ---------------------------------------------------------------------------

def test_saturation_flag_first_step():
    """First step → no history → saturation flag is 0."""
    feats = extract_step_features(
        step=0,
        current_texts=["New entity: London."],
        current_doc_ids=["doc"],
        current_scores=[1.0],
        history_doc_ids=set(),
        history_entities=set(),
        prev_entity_counts=[],
        saturation_window=2,
        saturation_threshold=1.0,
    )
    assert feats["saturation_flag"] == 0.0


def test_saturation_flag_fires_on_low_gain():
    """Rolling average of entity counts is 0 → saturation flag = 1."""
    feats = extract_step_features(
        step=3,
        current_texts=["The quick brown fox."],  # Likely 0 new entities
        current_doc_ids=["doc"],
        current_scores=[0.5],
        history_doc_ids=set(),
        history_entities=set(),
        # Simulate two previous steps with 0 new entities.
        prev_entity_counts=[0.0, 0.0],
        saturation_window=2,
        saturation_threshold=1.0,
    )
    # With 0 new entities this step and 0.0 history, rolling avg ≤ threshold.
    assert feats["saturation_flag"] == 1.0


def test_saturation_not_fired_on_high_gain():
    """Rolling average is high → saturation flag = 0."""
    feats = extract_step_features(
        step=2,
        current_texts=["Albert Einstein born 1879 Germany Nobel Prize Bern."],
        current_doc_ids=["doc"],
        current_scores=[2.0],
        history_doc_ids=set(),
        history_entities=set(),
        prev_entity_counts=[10.0, 8.0],  # High recent gain
        saturation_window=2,
        saturation_threshold=1.0,
    )
    assert feats["saturation_flag"] == 0.0


# ---------------------------------------------------------------------------
# TrajectoryFeatureExtractor
# ---------------------------------------------------------------------------

def test_extractor_returns_correct_length():
    """Extractor should return one feature dict per step."""
    steps = [
        make_step(0, ["Text about Paris France."], ["doc_A|||0"], [3.0]),
        make_step(1, ["Text about London UK."], ["doc_B|||0"], [2.0]),
        make_step(2, ["Text about Paris France."], ["doc_A|||0"], [1.5]),  # Repeated doc
    ]
    extractor = TrajectoryFeatureExtractor(saturation_window=2, saturation_threshold=1.0)
    feats = extractor.extract(steps)
    assert len(feats) == 3


def test_extractor_step_2_has_overlap():
    """Third step retrieves a doc from step 0 → overlap > 0."""
    steps = [
        make_step(0, ["Paris is the capital of France."], ["doc_A|||0"], [3.0]),
        make_step(1, ["London is in England."], ["doc_B|||0"], [2.0]),
        make_step(2, ["Paris is the capital of France."], ["doc_A|||0"], [1.5]),
    ]
    extractor = TrajectoryFeatureExtractor()
    feats = extractor.extract(steps)
    # At step 2, doc_A was already in history after step 0.
    assert feats[2]["doc_overlap_ratio"] == 1.0


def test_extractor_step_0_no_overlap():
    """First step should always have 0 overlap."""
    steps = [make_step(0, ["Some text."], ["doc_A|||0"], [5.0])]
    extractor = TrajectoryFeatureExtractor()
    feats = extractor.extract(steps)
    assert feats[0]["doc_overlap_ratio"] == 0.0


# ---------------------------------------------------------------------------
# Feature vector builder
# ---------------------------------------------------------------------------

def test_build_feature_vector_length():
    """Feature vector must have the same length as FEATURE_NAMES."""
    sa_score = 0.65
    sb = {
        "new_entity_count": 3.0,
        "new_entity_ratio": 0.6,
        "doc_overlap_ratio": 0.33,
        "new_doc_count": 2.0,
        "score_margin": 0.4,
        "saturation_flag": 0.0,
        "step": 1.0,
    }
    fv = build_feature_vector(sa_score, sb)
    assert len(fv) == len(FEATURE_NAMES)


def test_build_feature_vector_first_element_is_stream_a():
    """First element of the feature vector should be stream_a_score."""
    sa_score = 0.77
    sb = {
        "new_entity_count": 0.0,
        "new_entity_ratio": 0.0,
        "doc_overlap_ratio": 0.0,
        "new_doc_count": 0.0,
        "score_margin": 0.0,
        "saturation_flag": 0.0,
        "step": 0.0,
    }
    fv = build_feature_vector(sa_score, sb)
    assert fv[0] == sa_score


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        test_doc_overlap_zero_first_step,
        test_doc_overlap_full_repeat,
        test_doc_overlap_partial,
        test_score_margin_single_doc,
        test_score_margin_two_equal_scores,
        test_score_margin_spread,
        test_saturation_flag_first_step,
        test_saturation_flag_fires_on_low_gain,
        test_saturation_not_fired_on_high_gain,
        test_extractor_returns_correct_length,
        test_extractor_step_2_has_overlap,
        test_extractor_step_0_no_overlap,
        test_build_feature_vector_length,
        test_build_feature_vector_first_element_is_stream_a,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"  ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed.")
