"""test_labels.py — Unit tests for ground-truth label computation.

All tests use synthetic data, not real HotpotQA examples.
These tests verify the label logic only, not any real experiment results.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.labels import (
    compute_step_label,
    find_earliest_sufficient_step,
    coverage_at_step,
    label_trajectory,
)


# ---------------------------------------------------------------------------
# Fixtures — synthetic context and supporting facts
# ---------------------------------------------------------------------------

def make_context():
    """Synthetic HotpotQA context: two passages, two sentences each."""
    return [
        ["Passage A", ["Sentence A0: Albert was born in 1879.", "Sentence A1: He won the Nobel Prize."]],
        ["Passage B", ["Sentence B0: Marie was born in Poland.", "Sentence B1: She discovered radium."]],
    ]


def make_supporting_facts():
    """All four sentences are supporting facts."""
    return [
        ["Passage A", 0],
        ["Passage A", 1],
        ["Passage B", 0],
        ["Passage B", 1],
    ]


# ---------------------------------------------------------------------------
# Tests: compute_step_label
# ---------------------------------------------------------------------------

def test_no_evidence_not_sufficient():
    """Empty accumulated evidence → evidence not sufficient."""
    result = compute_step_label(
        accumulated_evidence="",
        supporting_facts=make_supporting_facts(),
        context=make_context(),
    )
    assert result["evidence_sufficient"] is False
    assert result["coverage_fraction"] == 0.0
    assert len(result["missing_facts"]) == 4


def test_all_evidence_sufficient():
    """All supporting sentences present → evidence sufficient."""
    evidence = (
        "Sentence A0: Albert was born in 1879. "
        "Sentence A1: He won the Nobel Prize. "
        "Sentence B0: Marie was born in Poland. "
        "Sentence B1: She discovered radium."
    )
    result = compute_step_label(
        accumulated_evidence=evidence,
        supporting_facts=make_supporting_facts(),
        context=make_context(),
    )
    assert result["evidence_sufficient"] is True
    assert result["coverage_fraction"] == 1.0
    assert len(result["missing_facts"]) == 0


def test_partial_evidence():
    """Only some supporting sentences present → not sufficient, partial coverage."""
    evidence = "Sentence A0: Albert was born in 1879. Sentence A1: He won the Nobel Prize."
    result = compute_step_label(
        accumulated_evidence=evidence,
        supporting_facts=make_supporting_facts(),
        context=make_context(),
    )
    assert result["evidence_sufficient"] is False
    assert result["coverage_fraction"] == 0.5
    assert len(result["covered_facts"]) == 2
    assert len(result["missing_facts"]) == 2


def test_single_supporting_fact():
    """One supporting fact, present → sufficient."""
    context = [["P", ["The cat sat on the mat."]]]
    sf = [["P", 0]]
    result = compute_step_label(
        accumulated_evidence="The cat sat on the mat.",
        supporting_facts=sf,
        context=context,
    )
    assert result["evidence_sufficient"] is True
    assert result["coverage_fraction"] == 1.0


def test_supporting_fact_missing_title():
    """A supporting fact with a title not in context → treated as missing."""
    context = [["Passage A", ["Sentence A0."]]]
    sf = [["Passage A", 0], ["Nonexistent Title", 0]]
    result = compute_step_label(
        accumulated_evidence="Sentence A0.",
        supporting_facts=sf,
        context=context,
    )
    # The nonexistent title means one fact is missing.
    assert result["evidence_sufficient"] is False
    assert result["coverage_fraction"] == 0.5


def test_supporting_fact_out_of_range_index():
    """A supporting fact with sentence index out of range → treated as missing."""
    context = [["P", ["Only one sentence."]]]
    sf = [["P", 5]]  # index 5 does not exist
    result = compute_step_label(
        accumulated_evidence="Only one sentence.",
        supporting_facts=sf,
        context=context,
    )
    assert result["evidence_sufficient"] is False
    assert result["coverage_fraction"] == 0.0


def test_empty_supporting_facts():
    """No supporting facts → coverage=1.0 but evidence_sufficient=False (n_total=0)."""
    result = compute_step_label(
        accumulated_evidence="Some text.",
        supporting_facts=[],
        context=make_context(),
    )
    # Coverage is 1.0 (vacuously), but evidence_sufficient is False
    # because n_total == 0 is guarded.
    assert result["coverage_fraction"] == 1.0
    assert result["evidence_sufficient"] is False


# ---------------------------------------------------------------------------
# Tests: label_trajectory
# ---------------------------------------------------------------------------

def _make_synthetic_record():
    return {
        "_id": "test-001",
        "question": "Who was born in 1879?",
        "answer": "Albert",
        "supporting_facts": [["Passage A", 0]],
        "context": [
            ["Passage A", ["Sentence A0: Albert was born in 1879.", "Sentence A1: He won the Nobel Prize."]],
        ],
    }


def _make_synthetic_trajectory():
    """Two steps: step 0 missing evidence, step 1 has it."""
    return [
        {
            "step": 0,
            "query": "Who was born in 1879?",
            "retrieved_doc_ids": ["Passage B|||0"],
            "retrieved_texts": ["Sentence B0: some irrelevant text."],
            "bm25_scores": [1.0],
            "accumulated_doc_ids": ["Passage B|||0"],
            "accumulated_evidence": "Sentence B0: some irrelevant text.",
        },
        {
            "step": 1,
            "query": "Albert Nobel Prize",
            "retrieved_doc_ids": ["Passage A|||0"],
            "retrieved_texts": ["Sentence A0: Albert was born in 1879."],
            "bm25_scores": [2.5],
            "accumulated_doc_ids": ["Passage B|||0", "Passage A|||0"],
            "accumulated_evidence": (
                "Sentence B0: some irrelevant text. "
                "Sentence A0: Albert was born in 1879."
            ),
        },
    ]


def test_label_trajectory_step0_not_sufficient():
    record = _make_synthetic_record()
    traj = _make_synthetic_trajectory()
    labelled = label_trajectory(traj, record)
    assert labelled[0]["label"]["evidence_sufficient"] is False


def test_label_trajectory_step1_sufficient():
    record = _make_synthetic_record()
    traj = _make_synthetic_trajectory()
    labelled = label_trajectory(traj, record)
    assert labelled[1]["label"]["evidence_sufficient"] is True


def test_find_earliest_sufficient_step():
    record = _make_synthetic_record()
    traj = _make_synthetic_trajectory()
    labelled = label_trajectory(traj, record)
    earliest = find_earliest_sufficient_step(labelled)
    assert earliest == 1


def test_find_earliest_sufficient_step_never():
    """If evidence is never sufficient, return None."""
    record = _make_synthetic_record()
    traj = [
        {
            "step": 0,
            "query": "test",
            "retrieved_doc_ids": [],
            "retrieved_texts": [],
            "bm25_scores": [],
            "accumulated_doc_ids": [],
            "accumulated_evidence": "irrelevant text",
        }
    ]
    labelled = label_trajectory(traj, record)
    assert find_earliest_sufficient_step(labelled) is None


def test_coverage_at_step():
    record = _make_synthetic_record()
    traj = _make_synthetic_trajectory()
    labelled = label_trajectory(traj, record)
    assert coverage_at_step(labelled, step=0) == 0.0
    assert coverage_at_step(labelled, step=1) == 1.0


def test_coverage_at_step_missing():
    """Non-existent step returns 0.0."""
    record = _make_synthetic_record()
    traj = _make_synthetic_trajectory()
    labelled = label_trajectory(traj, record)
    assert coverage_at_step(labelled, step=99) == 0.0


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    tests = [
        test_no_evidence_not_sufficient,
        test_all_evidence_sufficient,
        test_partial_evidence,
        test_single_supporting_fact,
        test_supporting_fact_missing_title,
        test_supporting_fact_out_of_range_index,
        test_empty_supporting_facts,
        test_label_trajectory_step0_not_sufficient,
        test_label_trajectory_step1_sufficient,
        test_find_earliest_sufficient_step,
        test_find_earliest_sufficient_step_never,
        test_coverage_at_step,
        test_coverage_at_step_missing,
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
            print(f"  ERROR {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} tests passed.")
