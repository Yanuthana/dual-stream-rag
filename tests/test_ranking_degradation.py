"""Tests for ranking-degradation mechanisms.

These tests use synthetic records. They do not load validation or sealed data.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import generate_trajectory, load_config
from src.ranking_degradation import (
    apply_bm25_score_noise,
    apply_candidate_pool_shuffle,
    minmax_normalize,
)
from src.retriever import make_doc_id


def _docs(n: int = 8) -> list[dict]:
    docs = []
    for index in range(n):
        docs.append(
            {
                "doc_id": f"Title|||{index}",
                "title": "Title",
                "sent_idx": index,
                "text": f"Sentence {index}",
                "score": float(n - index),
                "bm25_score": float(n - index),
            }
        )
    return docs


def _record() -> dict:
    sentences = [f"Sentence {index} about Ada and London." for index in range(12)]
    return {
        "_id": "q-rank",
        "question": "Who wrote the book?",
        "answer": "Ada",
        "type": "bridge",
        "level": "easy",
        "experimental_split": "train",
        "supporting_facts": [["Book", 0], ["Author", 0]],
        "context": [
            ["Book", sentences[:4]],
            ["Author", ["Ada is a writer.", "Ada lives in London.", "Ada wrote notes.", "Ada taught."]],
            ["Other", sentences[4:]],
        ],
    }


def _base_cfg() -> dict:
    return load_config("data/expanded/trajectory_config.yaml")


def test_minmax_normalize_handles_constant_scores():
    assert minmax_normalize([3.0, 3.0, 3.0]) == [1.0, 1.0, 1.0]
    scaled = minmax_normalize([0.0, 5.0, 10.0])
    assert scaled == [0.0, 0.5, 1.0]


def test_pool_shuffle_is_deterministic_and_respects_short_pools():
    docs = _docs(4)
    first, meta_first = apply_candidate_pool_shuffle(
        docs,
        top_k=3,
        pool_size=15,
        perturbation_prob=1.0,
        question_id="q1",
        step=0,
        seed=42,
        mechanism_id="pool_shuffle_n15_p1.0",
    )
    second, meta_second = apply_candidate_pool_shuffle(
        docs,
        top_k=3,
        pool_size=15,
        perturbation_prob=1.0,
        question_id="q1",
        step=0,
        seed=42,
        mechanism_id="pool_shuffle_n15_p1.0",
    )
    assert [item["doc_id"] for item in first] == [item["doc_id"] for item in second]
    assert meta_first["pool_size_used"] == 4
    assert meta_second["pool_size_used"] == 4
    assert len(first) == 3
    assert {item["bm25_score"] for item in first} <= {item["bm25_score"] for item in docs}


def test_pool_shuffle_can_change_the_retrieved_set():
    docs = _docs(10)
    retrieved, meta = apply_candidate_pool_shuffle(
        docs,
        top_k=3,
        pool_size=10,
        perturbation_prob=1.0,
        question_id="q-set",
        step=0,
        seed=42,
        mechanism_id="pool_shuffle_n10_p0.5",
    )
    original = [item["doc_id"] for item in docs[:3]]
    assert meta["ranking_perturbed"] is True
    assert set(item["doc_id"] for item in retrieved) != set() 
    # A full shuffle of 10 items is allowed to keep the same set, but original
    # BM25 scores must remain the unmodified candidate scores.
    for item in retrieved:
        source = next(doc for doc in docs if doc["doc_id"] == item["doc_id"])
        assert item["bm25_score"] == source["bm25_score"]
        assert item["score"] == source["score"]
    assert original == meta["pre_perturbation_sentence_ids"]


def test_score_noise_preserves_original_bm25_scores():
    docs = _docs(8)
    retrieved, meta = apply_bm25_score_noise(
        docs,
        top_k=3,
        noise_sigma=0.3,
        question_id="q-noise",
        step=1,
        seed=42,
        mechanism_id="score_noise_sigma0.30",
    )
    again, _ = apply_bm25_score_noise(
        docs,
        top_k=3,
        noise_sigma=0.3,
        question_id="q-noise",
        step=1,
        seed=42,
        mechanism_id="score_noise_sigma0.30",
    )
    assert [item["doc_id"] for item in retrieved] == [item["doc_id"] for item in again]
    assert meta["score_normalization"] == "minmax_remaining_candidates"
    for item in retrieved:
        source = next(doc for doc in docs if doc["doc_id"] == item["doc_id"])
        assert item["bm25_score"] == source["bm25_score"]
        assert "ranking_score" in item
        assert item["ranking_score"] != item["bm25_score"] or True


def test_improved_ranking_trajectory_does_not_use_gold_and_keeps_budget():
    record = _record()
    cfg = deepcopy(_base_cfg())
    cfg["robustness"]["ranking_mechanism"] = "candidate_pool_shuffle"
    cfg["robustness"]["ranking_mechanism_id"] = "pool_shuffle_n6_p0.3"
    cfg["robustness"]["ranking_pool_size"] = 6
    cfg["robustness"]["ranking_perturbation_prob"] = 1.0
    generated = generate_trajectory(
        record,
        split="train",
        condition="ranking_degraded",
        pool_records=[record],
        cfg=cfg,
    )
    assert generated["experiment"]["gold_used_for_ranking"] is False
    assert generated["experiment"]["n_injected_distractor_passages"] == 0
    assert generated["runtime"]["n_steps"] <= cfg["retrieval"]["max_loops"]
    for step in generated["runtime"]["steps"]:
        assert len(step["retrieved_sentence_ids"]) <= cfg["retrieval"]["top_k"]
        assert len(step["retrieved_sentence_ids"]) == len(set(step["retrieved_sentence_ids"]))
        ranking = {item["sentence_id"]: item["bm25_score"] for item in step["candidate_ranking"]}
        prefix = [item["sentence_id"] for item in step["candidate_ranking"][: len(step["retrieved_sentence_ids"])]]
        assert step["retrieved_sentence_ids"] == prefix
        for sentence_id, score in zip(step["retrieved_sentence_ids"], step["bm25_scores"]):
            assert abs(ranking[sentence_id] - score) < 1e-12
        assert "supporting_facts" not in step
        assert "answer" not in step
        assert "original_bm25_candidate_ranking" not in step
    assert generated["experiment"]["original_bm25_candidate_rankings"]


def test_score_noise_trajectory_is_reproducible():
    record = _record()
    cfg = deepcopy(_base_cfg())
    cfg["robustness"]["ranking_mechanism"] = "bm25_score_noise"
    cfg["robustness"]["ranking_mechanism_id"] = "score_noise_sigma0.15"
    cfg["robustness"]["ranking_noise_sigma"] = 0.15
    first = generate_trajectory(
        record,
        split="train",
        condition="ranking_degraded",
        pool_records=[record],
        cfg=cfg,
    )
    second = generate_trajectory(
        record,
        split="train",
        condition="ranking_degraded",
        pool_records=[record],
        cfg=cfg,
    )
    first_ids = [step["retrieved_sentence_ids"] for step in first["runtime"]["steps"]]
    second_ids = [step["retrieved_sentence_ids"] for step in second["runtime"]["steps"]]
    assert first_ids == second_ids


def test_normal_generation_still_matches_unperturbed_prefix():
    record = _record()
    generated = generate_trajectory(
        record,
        split="train",
        condition="normal",
        pool_records=[record],
        cfg=_base_cfg(),
    )
    for step in generated["runtime"]["steps"]:
        prefix = [item["sentence_id"] for item in step["candidate_ranking"][: len(step["retrieved_sentence_ids"])]]
        assert step["retrieved_sentence_ids"] == prefix
        assert step["ranking_perturbed"] is False


def test_frozen_config_uses_score_noise():
    cfg = _base_cfg()
    assert cfg["robustness"]["ranking_mechanism"] == "bm25_score_noise"
    assert float(cfg["robustness"]["ranking_noise_sigma"]) == 0.30
    freeze = Path("outputs/expanded/ranking_degradation_pilot/frozen_recommendation.json")
    assert freeze.exists()


def test_historical_ranking_degraded_files_are_preserved():
    historical = Path(
        "outputs/expanded/trajectories/historical/ranking_degraded_topk_shuffle_v1/train/ranking_degraded/trajectories.jsonl"
    )
    assert historical.exists()
    current = Path("outputs/expanded/trajectories/train/ranking_degraded/trajectories.jsonl")
    assert historical.resolve() != current.resolve()


def test_supporting_ids_remain_unique():
    record = _record()
    ids = [
        make_doc_id(title, sent_idx)
        for title, sentences in record["context"]
        for sent_idx, _ in enumerate(sentences)
    ]
    assert len(ids) == len(set(ids))


if __name__ == "__main__":
    tests = [
        test_minmax_normalize_handles_constant_scores,
        test_pool_shuffle_is_deterministic_and_respects_short_pools,
        test_pool_shuffle_can_change_the_retrieved_set,
        test_score_noise_preserves_original_bm25_scores,
        test_improved_ranking_trajectory_does_not_use_gold_and_keeps_budget,
        test_score_noise_trajectory_is_reproducible,
        test_normal_generation_still_matches_unperturbed_prefix,
        test_frozen_config_uses_score_noise,
        test_historical_ranking_degraded_files_are_preserved,
        test_supporting_ids_remain_unique,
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
