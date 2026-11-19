"""test_stopping.py — Unit tests for stopping controller and baselines.

Uses synthetic steps with pre-computed stream_a and stream_b fields.
Does not require any real HotpotQA data, model downloads, or GPU.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.baselines import (
    FixedBudgetBaseline,
    SemanticOnlyBaseline,
    HeuristicBaseline,
    apply_policy,
)


# ---------------------------------------------------------------------------
# Synthetic step builder
# ---------------------------------------------------------------------------

def make_steps(
    n: int = 4,
    sa_scores: list[float] | None = None,
    overlap_ratios: list[float] | None = None,
    saturation_flags: list[float] | None = None,
    sufficient_at: int | None = None,
) -> list[dict]:
    """Build a synthetic enriched trajectory with n steps.

    Args:
        n: Number of steps.
        sa_scores: Stream A score per step.
        overlap_ratios: Document overlap ratio per step.
        saturation_flags: Saturation flag per step.
        sufficient_at: Step index where evidence becomes sufficient (None = never).
    """
    sa_scores = sa_scores or [0.3] * n
    overlap_ratios = overlap_ratios or [0.0] * n
    saturation_flags = saturation_flags or [0.0] * n

    steps = []
    for i in range(n):
        sufficient = sufficient_at is not None and i >= sufficient_at
        steps.append({
            "step": i,
            "query": f"query_{i}",
            "retrieved_doc_ids": [f"doc_{i}|||0"],
            "retrieved_texts": [f"Text at step {i}."],
            "bm25_scores": [1.0 / (i + 1)],
            "accumulated_doc_ids": [f"doc_{j}|||0" for j in range(i + 1)],
            "accumulated_evidence": " ".join(f"Text at step {j}." for j in range(i + 1)),
            "stream_a": {
                "score": sa_scores[i] if i < len(sa_scores) else 0.3,
                "mode": "test_mock",
            },
            "stream_b": {
                "new_entity_count": 2.0,
                "new_entity_ratio": 0.5,
                "doc_overlap_ratio": overlap_ratios[i] if i < len(overlap_ratios) else 0.0,
                "new_doc_count": 1.0,
                "score_margin": 0.5,
                "saturation_flag": saturation_flags[i] if i < len(saturation_flags) else 0.0,
                "step": float(i),
            },
            "label": {
                "evidence_sufficient": sufficient,
                "coverage_fraction": 1.0 if sufficient else float(i) / n,
                "covered_facts": [],
                "missing_facts": [],
            },
        })
    return steps


# ---------------------------------------------------------------------------
# Baseline A: Fixed Budget
# ---------------------------------------------------------------------------

def test_fixed_budget_always_uses_last_step():
    fb = FixedBudgetBaseline()
    steps = make_steps(n=4)
    result = fb.predict(steps)
    assert result["stopping_step"] == 3
    assert result["n_loops"] == 4
    assert result["stopped_early"] is False


def test_fixed_budget_single_step():
    fb = FixedBudgetBaseline()
    steps = make_steps(n=1)
    result = fb.predict(steps)
    assert result["stopping_step"] == 0
    assert result["n_loops"] == 1


# ---------------------------------------------------------------------------
# Baseline B: Semantic-Only
# ---------------------------------------------------------------------------

def test_semantic_stops_when_threshold_met():
    sem = SemanticOnlyBaseline(threshold=0.7)
    # Steps 0,1 below threshold; step 2 above.
    steps = make_steps(n=4, sa_scores=[0.4, 0.6, 0.8, 0.9])
    result = sem.predict(steps)
    assert result["stopping_step"] == 2
    assert result["n_loops"] == 3
    assert result["stopped_early"] is True


def test_semantic_runs_to_end_if_threshold_never_met():
    sem = SemanticOnlyBaseline(threshold=0.95)
    steps = make_steps(n=4, sa_scores=[0.3, 0.4, 0.5, 0.6])
    result = sem.predict(steps)
    assert result["stopping_step"] == 3
    assert result["stopped_early"] is False


def test_semantic_stops_on_first_step_if_above_threshold():
    sem = SemanticOnlyBaseline(threshold=0.5)
    steps = make_steps(n=3, sa_scores=[0.9, 0.1, 0.1])
    result = sem.predict(steps)
    assert result["stopping_step"] == 0
    assert result["n_loops"] == 1


# ---------------------------------------------------------------------------
# Baseline C: Heuristic
# ---------------------------------------------------------------------------

def test_heuristic_stops_when_all_conditions_met():
    heur = HeuristicBaseline(overlap_min=0.5, min_semantic=0.3)
    steps = make_steps(
        n=4,
        sa_scores=[0.1, 0.1, 0.6, 0.8],
        overlap_ratios=[0.0, 0.3, 0.7, 0.8],
        saturation_flags=[0.0, 0.0, 1.0, 1.0],
    )
    result = heur.predict(steps)
    # Step 2: saturation=1, overlap=0.7>=0.5, semantic=0.6>=0.3 → STOP
    assert result["stopping_step"] == 2


def test_heuristic_does_not_stop_without_saturation():
    heur = HeuristicBaseline(overlap_min=0.5, min_semantic=0.3)
    steps = make_steps(
        n=4,
        sa_scores=[0.8, 0.8, 0.8, 0.8],
        overlap_ratios=[0.9, 0.9, 0.9, 0.9],
        saturation_flags=[0.0, 0.0, 0.0, 0.0],  # Never saturated
    )
    result = heur.predict(steps)
    # None of the conditions trigger, so runs to end.
    assert result["stopped_early"] is False


def test_heuristic_does_not_stop_without_semantic_check():
    heur = HeuristicBaseline(overlap_min=0.5, min_semantic=0.7)
    steps = make_steps(
        n=4,
        sa_scores=[0.2, 0.2, 0.2, 0.2],  # Always below min_semantic
        overlap_ratios=[0.9, 0.9, 0.9, 0.9],
        saturation_flags=[1.0, 1.0, 1.0, 1.0],
    )
    result = heur.predict(steps)
    # Saturation and overlap ok, but semantic check fails → runs to end.
    assert result["stopped_early"] is False


# ---------------------------------------------------------------------------
# apply_policy helper
# ---------------------------------------------------------------------------

def test_apply_policy_stops_on_first_match():
    steps = make_steps(n=5)
    # Policy stops at step 1.
    result = apply_policy(steps, lambda sd: sd["step"] == 1)
    assert result["stopping_step"] == 1
    assert result["n_loops"] == 2


def test_apply_policy_no_match_returns_last():
    steps = make_steps(n=4)
    result = apply_policy(steps, lambda sd: False)
    assert result["stopping_step"] == 3


# ---------------------------------------------------------------------------
# Premature stop detection
# ---------------------------------------------------------------------------

def test_premature_stop_when_stopped_early_and_not_sufficient():
    sem = SemanticOnlyBaseline(threshold=0.7)
    # Steps with high SA score at step 1, but evidence not sufficient there.
    steps = make_steps(n=4, sa_scores=[0.3, 0.8, 0.9, 0.9], sufficient_at=3)
    result = sem.predict(steps)
    # Stops at step 1 (SA >= 0.7), but evidence sufficient only at step 3.
    assert result["stopping_step"] == 1
    assert result["stopping_label"]["evidence_sufficient"] is False


def test_correct_stop_when_stopped_and_sufficient():
    sem = SemanticOnlyBaseline(threshold=0.7)
    # Evidence sufficient at step 1; SA score also above threshold at step 1.
    steps = make_steps(n=4, sa_scores=[0.3, 0.8, 0.9, 0.9], sufficient_at=1)
    result = sem.predict(steps)
    assert result["stopping_step"] == 1
    assert result["stopping_label"]["evidence_sufficient"] is True


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        test_fixed_budget_always_uses_last_step,
        test_fixed_budget_single_step,
        test_semantic_stops_when_threshold_met,
        test_semantic_runs_to_end_if_threshold_never_met,
        test_semantic_stops_on_first_step_if_above_threshold,
        test_heuristic_stops_when_all_conditions_met,
        test_heuristic_does_not_stop_without_saturation,
        test_heuristic_does_not_stop_without_semantic_check,
        test_apply_policy_stops_on_first_match,
        test_apply_policy_no_match_returns_last,
        test_premature_stop_when_stopped_early_and_not_sufficient,
        test_correct_stop_when_stopped_and_sufficient,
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
