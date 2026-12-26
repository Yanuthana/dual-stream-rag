"""Tests for JEV input construction, cache compatibility, and leakage prevention.

These tests use a fake TypeSafe client. They do not call the external API and
do not load the sealed fresh test.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.jev_score_generation import (
    InferenceCache,
    JevClient,
    build_jev_input,
    load_score_config,
    score_states,
    state_id,
)
from src.semantic_verifier import jev_evidence_sha256


class FakeClient:
    def __init__(self, model="jev-1.14.0", fail_times=0):
        self.model = model
        self.calls = []
        self.fail_times = fail_times

    def system_one(self, *, state, questions, model=None):
        self.calls.append({"state": state, "model": model, "instructions": questions["sufficient"].instructions})
        if self.fail_times > 0:
            self.fail_times -= 1
            from typesafe_sdk import TypeSafeAPITimeoutError

            raise TypeSafeAPITimeoutError("temporary timeout")
        if "nano" in str(self.model):
            resolved = "nano-jev"
        else:
            resolved = self.model
        paragraphs = state["paragraphs"]
        score = 0.91 if "SUFFICIENT_MARK" in paragraphs else 0.12
        return SimpleNamespace(
            model=resolved,
            nouls={"sufficient": SimpleNamespace(noul=score)},
            usage=SimpleNamespace(input_tokens=32, output_tokens=4),
        )


def _cfg(tmpdir: Path) -> dict:
    cfg = load_score_config()
    cfg["outputs"]["root"] = str(tmpdir / "jev_scores")
    cfg["cache"]["concurrency"] = 1
    cfg["cache"]["checkpoint_every"] = 1
    cfg["cache"]["retry_backoff_sec"] = 0.0
    cfg["cache"]["reuse_historical_if_hash_and_model_match"] = False
    return cfg


def _trajectory(question_id="q1", condition="normal", evidence_suffix=""):
    step0_text = "Alpha fact. " + evidence_suffix
    step1_text = step0_text + " SUFFICIENT_MARK later fact."
    return {
        "question_id": question_id,
        "split": "train",
        "condition": condition,
        "retrieval_config_id": "expanded_dev_bm25_v2",
        "runtime": {
            "question": "Who wrote the book?",
            "question_type": "bridge",
            "n_steps": 2,
            "failure": None,
            "termination_reason": "budget_exhausted",
            "steps": [
                {
                    "step": 0,
                    "accumulated_sentences": [{"text": step0_text, "sentence_id": "Book|||0"}],
                    "accumulated_evidence": step0_text,
                    "accumulated_sentence_ids": ["Book|||0"],
                    "previously_accumulated_sentence_ids": [],
                    "newly_added_sentence_ids": ["Book|||0"],
                },
                {
                    "step": 1,
                    "accumulated_sentences": [
                        {"text": step0_text, "sentence_id": "Book|||0"},
                        {"text": "SUFFICIENT_MARK later fact.", "sentence_id": "Book|||1"},
                    ],
                    "accumulated_evidence": step1_text,
                    "accumulated_sentence_ids": ["Book|||0", "Book|||1"],
                    "previously_accumulated_sentence_ids": ["Book|||0"],
                    "newly_added_sentence_ids": ["Book|||1"],
                },
            ],
        },
        "supervision": {
            "answer": "Ada",
            "supporting_facts": [["Book", 0], ["Book", 1]],
        },
        "experiment": {"condition": condition, "ranking_mechanism": "bm25_score_noise"},
    }


def test_input_uses_runtime_evidence_and_excludes_gold():
    cfg = load_score_config()
    traj = _trajectory()
    built = build_jev_input(traj, traj["runtime"]["steps"][0], cfg)
    assert built["model_input"] == {
        "question": "Who wrote the book?",
        "paragraphs": traj["runtime"]["steps"][0]["accumulated_evidence"],
    }
    blob = json.dumps(built["model_input"])
    assert "Ada" not in blob
    assert "supporting_facts" not in blob
    assert "normal" not in blob
    assert built["sentence_selection_applied"] is False
    assert built["truncation_applied"] is False
    assert built["input_hash"] == jev_evidence_sha256(
        built["question"], built["paragraphs"]
    )


def test_future_evidence_is_rejected():
    cfg = load_score_config()
    traj = _trajectory()
    bad = dict(traj["runtime"]["steps"][1])
    bad["previously_accumulated_sentence_ids"] = ["Book|||9"]
    try:
        build_jev_input(traj, bad, cfg)
    except RuntimeError as exc:
        assert "Future or reordered" in str(exc)
        return
    raise AssertionError("future evidence was accepted")


def test_score_extraction_and_model_pin():
    cfg = load_score_config()
    client = FakeClient()
    jev = JevClient(cfg, client=client)
    result = jev.score("Q", "Some paragraphs")
    assert result["interpreted_score"] == 0.12
    assert result["model"] == "jev-1.14.0"
    assert client.calls[0]["model"] == "jev-1.14.0"
    assert "every fact needed" in client.calls[0]["instructions"]


def test_unexpected_model_is_rejected():
    cfg = load_score_config()
    jev = JevClient(cfg, client=FakeClient(model="jev-1.16.0"))
    try:
        jev.score("Q", "paragraphs")
    except RuntimeError as exc:
        assert "expected frozen model" in str(exc)
        return
    raise AssertionError("a different JEV version was accepted")


def test_cache_resume_and_identical_input_reuse():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = _cfg(tmp_path)
        traj_dir = tmp_path / "trajectories" / "train" / "normal"
        traj_dir.mkdir(parents=True)
        rows = [_trajectory("q1"), _trajectory("q2")]
        # q2 shares q1 evidence so identical-input reuse can fire.
        (traj_dir / "trajectories.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        cfg["trajectory_root"] = str(tmp_path / "trajectories")

        client = FakeClient()
        first = score_states(
            cfg,
            [("train", "normal", {"q1", "q2"})],
            client=client,
            interrupt_after=1,
        )
        assert first["interrupted"] is True
        calls_after_interrupt = len(client.calls)
        second = score_states(cfg, [("train", "normal", {"q1", "q2"})], client=client)
        assert second["failed"] == 0
        cache = InferenceCache(cfg)
        assert cache.lookup_state(state_id("train", "normal", "q1", 0), build_jev_input(rows[0], rows[0]["runtime"]["steps"][0], cfg)["input_hash"])
        # Resume must not rescore completed compatible inputs, and identical
        # q1/q2 inputs must not double the API calls.
        assert len(client.calls) <= 4
        assert len(client.calls) >= calls_after_interrupt
        calls_after_resume = len(client.calls)
        third = score_states(cfg, [("train", "normal", {"q1", "q2"})], client=client)
        assert third["new_inference_calls"] == 0
        assert third["cache_hits"] == 4
        assert len(client.calls) == calls_after_resume
        assert calls_after_resume <= 2


def test_failed_scores_are_not_imputed():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cfg = _cfg(tmp_path)
        cfg["cache"]["max_retries"] = 1
        traj_dir = tmp_path / "trajectories" / "train" / "normal"
        traj_dir.mkdir(parents=True)
        row = _trajectory("q1")
        (traj_dir / "trajectories.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        cfg["trajectory_root"] = str(tmp_path / "trajectories")
        client = FakeClient(fail_times=5)
        stats = score_states(cfg, [("train", "normal", {"q1"})], client=client)
        assert stats["failed"] >= 1
        scores = (Path(cfg["outputs"]["root"]) / "train" / "normal" / "scores.jsonl").read_text()
        assert '"interpreted_score": 0.0' not in scores
        assert '"status": "failed"' in scores


def test_cache_index_write_is_thread_safe():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(Path(tmp))
        cache = InferenceCache(cfg)
        errors = []

        def writer(index: int) -> None:
            try:
                cache.append_inference(
                    {
                        "compatibility_key": cache.compatibility_key(f"h{index}"),
                        "input_hash": f"h{index}",
                        "score_config_id": cfg["score_config_id"],
                        "input_preparation_version": cfg["input_preparation_version"],
                        "model": "jev-1.14.0",
                        "interpreted_score": 0.5,
                        "status": "success",
                    }
                )
                cache.write_index()
            except Exception as exc:  # noqa: BLE001 - collect concurrent failures
                errors.append(exc)

        threads = [threading.Thread(target=writer, args=(index,)) for index in range(20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        payload = json.loads(Path(cfg["outputs"]["root"], "cache", "inference_index.json").read_text())
        assert payload["n_success"] == 20


def test_incompatible_cache_is_not_reused():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _cfg(Path(tmp))
        cache = InferenceCache(cfg)
        cache.append_inference(
            {
                "compatibility_key": cache.compatibility_key("abc"),
                "input_hash": "abc",
                "score_config_id": cfg["score_config_id"],
                "input_preparation_version": "old_prep",
                "model": "jev-1.14.0",
                "interpreted_score": 0.99,
                "status": "success",
            }
        )
        assert cache.lookup_inference("abc") is None


if __name__ == "__main__":
    tests = [
        test_input_uses_runtime_evidence_and_excludes_gold,
        test_future_evidence_is_rejected,
        test_score_extraction_and_model_pin,
        test_unexpected_model_is_rejected,
        test_cache_resume_and_identical_input_reuse,
        test_failed_scores_are_not_imputed,
        test_incompatible_cache_is_not_reused,
        test_cache_index_write_is_thread_safe,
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
