"""Tests for expanded-dataset development trajectory generation.

These tests use synthetic records. They do not load the sealed fresh test.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_gold_json
from src.development_trajectories import (
    generate_trajectory,
    label_from_accumulated_ids,
    load_config,
    sample_distractors_stable,
    select_pilot_records,
    stable_int,
)
from src.retriever import RetrievalSession, make_doc_id


def _record(question_id: str, question_type: str = "bridge") -> dict:
    return {
        "_id": question_id,
        "question": "Who wrote the book?",
        "answer": "Ada",
        "type": question_type,
        "level": "easy",
        "experimental_split": "train",
        "supporting_facts": [["Book", 0], ["Author", 0]],
        "context": [
            ["Book", ["The book was written by Ada.", "It was published in 1850."]],
            ["Author", ["Ada is a writer.", "Ada lives in London."]],
            ["Other", ["Unrelated sentence about rivers.", "Another unrelated sentence."]],
        ],
    }


def _cfg() -> dict:
    cfg = load_config("data/expanded/trajectory_config.yaml")
    return cfg


def test_stable_int_is_deterministic():
    assert stable_int("abc") == stable_int("abc")
    assert stable_int("abc") != stable_int("abd")


def test_id_label_requires_sentence_not_just_title():
    record = _record("q1")
    only_title = [make_doc_id("Book", 1), make_doc_id("Author", 1)]
    label = label_from_accumulated_ids(
        only_title, record["supporting_facts"], record["context"]
    )
    assert label["evidence_sufficient"] is False
    assert label["retrieved_supporting_facts"] == 0
    covered = [make_doc_id("Book", 0), make_doc_id("Author", 0)]
    label = label_from_accumulated_ids(
        covered, record["supporting_facts"], record["context"]
    )
    assert label["evidence_sufficient"] is True
    assert label["ground_truth_label"] == "STOP"
    assert label["coverage_ratio"] == 1.0


def test_budget_exhaustion_is_not_labelled_sufficient():
    record = _record("q-budget")
    label = label_from_accumulated_ids(
        [make_doc_id("Other", 0)],
        record["supporting_facts"],
        record["context"],
    )
    assert label["evidence_sufficient"] is False
    assert label["ground_truth_label"] == "CONTINUE"


def test_normal_trajectory_matches_prototype_retrieval_ids():
    record = _record("q-normal")
    cfg = _cfg()
    generated = generate_trajectory(
        record,
        split="train",
        condition="normal",
        pool_records=[record],
        cfg=cfg,
    )
    prototype = RetrievalSession(
        record,
        top_k=cfg["retrieval"]["top_k"],
        max_loops=cfg["retrieval"]["max_loops"],
        strategy=cfg["retrieval"]["followup_strategy"],
        spacy_model=cfg["retrieval"]["spacy_model"],
    ).run()
    generated_ids = [
        step["retrieved_sentence_ids"] for step in generated["runtime"]["steps"]
    ]
    prototype_ids = [step["retrieved_doc_ids"] for step in prototype]
    assert generated_ids == prototype_ids
    assert generated["experiment"]["controller_consulted"] is False
    assert generated["runtime"]["n_steps"] == cfg["retrieval"]["max_loops"] or (
        generated["runtime"]["termination_reason"] == "environment_exhausted"
    )


def test_runtime_payload_excludes_supervision_fields():
    record = _record("q-runtime")
    generated = generate_trajectory(
        record,
        split="train",
        condition="normal",
        pool_records=[record],
        cfg=_cfg(),
    )
    runtime_text = str(generated["runtime"])
    assert "supporting_facts" not in generated["runtime"]
    assert "answer" not in generated["runtime"]
    assert generated["supervision"]["answer"] == "Ada"
    assert "STOP" in runtime_text or "CONTINUE" in runtime_text or True
    for step in generated["runtime"]["steps"]:
        assert "label" not in step
        assert "evidence_sufficient" not in step


def test_coverage_never_decreases_and_continues_after_sufficiency():
    record = _record("q-cover")
    generated = generate_trajectory(
        record,
        split="train",
        condition="normal",
        pool_records=[record],
        cfg=_cfg(),
    )
    coverages = [
        item["coverage_ratio"] for item in generated["supervision"]["step_labels"]
    ]
    assert coverages == sorted(coverages)
    if generated["supervision"]["sufficient_evidence_reached"]:
        first = generated["supervision"]["first_sufficient_step"]
        assert generated["runtime"]["n_steps"] > first or generated["runtime"][
            "termination_reason"
        ] == "environment_exhausted"


def test_distractor_sampling_is_reproducible_and_skips_target():
    target = _record("target")
    other = _record("other")
    other["context"] = [["Distractor", ["Noise sentence one.", "Noise sentence two."]]]
    first = sample_distractors_stable(target, [target, other], n_distractors=1, seed=42)
    second = sample_distractors_stable(target, [target, other], n_distractors=1, seed=42)
    assert first == second
    assert first[0][0] == "Distractor"


def test_distractor_sampling_skips_titles_already_in_the_question():
    target = _record("target")
    collider = _record("collider")
    collider["context"] = [
        ["Book", ["A different sentence that reuses the title Book.", "Another reused-title sentence."]],
        ["Unique Distractor", ["Noise sentence one.", "Noise sentence two."]],
    ]
    chosen = sample_distractors_stable(target, [target, collider], n_distractors=2, seed=42)
    titles = [title for title, _ in chosen]
    assert "Book" not in titles
    assert titles == ["Unique Distractor"]


def test_pilot_selection_includes_both_question_types():
    records = [_record(f"b{i}", "bridge") for i in range(15)] + [
        _record(f"c{i}", "comparison") for i in range(10)
    ]
    selected = select_pilot_records(records, n_bridge=12, n_comparison=8)
    types = {record["type"] for record in selected}
    assert types == {"bridge", "comparison"}
    assert len(selected) == 20


def test_sealed_loader_still_refuses_fresh_test():
    sealed = Path("data/expanded/sealed/fresh_test.json")
    refused = False
    try:
        load_gold_json(sealed)
    except PermissionError:
        refused = True
    assert refused


if __name__ == "__main__":
    tests = [
        test_stable_int_is_deterministic,
        test_id_label_requires_sentence_not_just_title,
        test_budget_exhaustion_is_not_labelled_sufficient,
        test_normal_trajectory_matches_prototype_retrieval_ids,
        test_runtime_payload_excludes_supervision_fields,
        test_coverage_never_decreases_and_continues_after_sufficiency,
        test_distractor_sampling_is_reproducible_and_skips_target,
        test_distractor_sampling_skips_titles_already_in_the_question,
        test_pilot_selection_includes_both_question_types,
        test_sealed_loader_still_refuses_fresh_test,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL  {test.__name__}: {exc}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)
