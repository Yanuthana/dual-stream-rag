"""test_stream_a_jev.py — Stream A uses TypeSafe Jev, not Nano-JEV.

The Jev client is replaced with a fake so these tests make no API calls.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.semantic_verifier import SemanticVerifier, is_jev_model


class _FakeClient:
    def __init__(self, model=None, **kwargs):
        self.model = model
        self.calls = []

    def system_one(self, *, state, questions, model=None):
        self.calls.append(
            {
                "state": state,
                "model": model,
                "question_type": questions["sufficient"].type,
                "instructions": questions["sufficient"].instructions,
            }
        )
        if state.get("paragraphs") == "FORCE_NANO":
            return SimpleNamespace(
                model="nano-jev",
                nouls={"sufficient": SimpleNamespace(noul=0.2)},
            )
        return SimpleNamespace(
            model="jev-1.14.0",
            nouls={"sufficient": SimpleNamespace(noul=0.81)},
        )


def test_model_names_accept_jev_and_reject_nano_jev():
    assert is_jev_model("jev-latest")
    assert is_jev_model("jev-1.14.0")
    assert is_jev_model("jev")
    assert not is_jev_model("nano-jev")
    assert not is_jev_model("sdmlai/nano-jev")
    assert not is_jev_model("sentence-transformers/all-MiniLM-L6-v2")


def test_refuses_nano_jev_model_name():
    try:
        SemanticVerifier(model_name="nano-jev", cache_dir=None)
    except ValueError as exc:
        assert "Nano-JEV" in str(exc)
        return
    raise AssertionError("nano-jev was accepted as a Stream A model")


def test_score_calls_jev_noul_and_records_version():
    created = {}

    def factory(model=None, **kwargs):
        client = _FakeClient(model=model)
        created["client"] = client
        return client

    import typesafe_sdk

    original = typesafe_sdk.TypeSafeClient
    typesafe_sdk.TypeSafeClient = factory
    try:
        verifier = SemanticVerifier(model_name="jev-latest", cache_dir=None)
        result = verifier.score(
            question="Who founded the college?",
            accumulated_evidence="The college was founded in 1826.",
        )
    finally:
        typesafe_sdk.TypeSafeClient = original

    assert verifier._mode == "jev"
    assert result["mode"] == "jev"
    assert result["score"] == 0.81
    assert result["model"] == "jev-1.14.0"
    assert "nano" not in result["model"]
    call = created["client"].calls[0]
    assert call["model"] == "jev-latest"
    assert call["question_type"] == "noul"
    assert call["state"]["question"] == "Who founded the college?"
    assert call["state"]["paragraphs"] == "The college was founded in 1826."
    assert "nano" not in call["instructions"].lower()


def test_rejects_a_nano_model_id_from_the_response():
    def factory(model=None, **kwargs):
        return _FakeClient(model=model)

    import typesafe_sdk

    original = typesafe_sdk.TypeSafeClient
    typesafe_sdk.TypeSafeClient = factory
    try:
        verifier = SemanticVerifier(model_name="jev-latest", cache_dir=None)
        try:
            verifier.score("Q", "FORCE_NANO")
        except RuntimeError as exc:
            assert "nano-jev" in str(exc)
            return
        raise AssertionError("a nano model id was accepted")
    finally:
        typesafe_sdk.TypeSafeClient = original


def test_jev_cache_does_not_read_the_cosine_cache():
    def factory(model=None, **kwargs):
        return _FakeClient(model=model)

    import typesafe_sdk

    original = typesafe_sdk.TypeSafeClient
    typesafe_sdk.TypeSafeClient = factory
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            (cache_dir / "stream_a_cache.json").write_text(
                '{"q1|||0": 0.11}', encoding="utf-8"
            )
            verifier = SemanticVerifier(model_name="jev-latest", cache_dir=cache_dir)
            result = verifier.score("Q", "Some evidence.", question_id="q1", step=0)
            assert result["cache_hit"] is False
            assert result["score"] == 0.81
            assert result["model"] == "jev-1.14.0"
            verifier.save_cache()
            assert (cache_dir / "stream_a_jev_cache.json").exists()
            cosine = (cache_dir / "stream_a_cache.json").read_text(encoding="utf-8")
            assert "0.81" not in cosine
    finally:
        typesafe_sdk.TypeSafeClient = original


def test_jev_cache_rejects_changed_evidence():
    created = {}

    def factory(model=None, **kwargs):
        client = _FakeClient(model=model)
        created["client"] = client
        return client

    import typesafe_sdk

    original = typesafe_sdk.TypeSafeClient
    typesafe_sdk.TypeSafeClient = factory
    try:
        with tempfile.TemporaryDirectory() as tmp:
            verifier = SemanticVerifier(model_name="jev-latest", cache_dir=tmp)
            first = verifier.score("Q", "evidence one", question_id="q", step=0)
            changed = verifier.score("Q", "evidence two", question_id="q", step=0)
            repeated = verifier.score("Q", "evidence two", question_id="q", step=0)
            assert first["cache_hit"] is False
            assert changed["cache_hit"] is False
            assert repeated["cache_hit"] is True
            assert repeated["model"] == "jev-1.14.0"
            assert len(created["client"].calls) == 2
    finally:
        typesafe_sdk.TypeSafeClient = original


if __name__ == "__main__":
    tests = [
        test_model_names_accept_jev_and_reject_nano_jev,
        test_refuses_nano_jev_model_name,
        test_score_calls_jev_noul_and_records_version,
        test_rejects_a_nano_model_id_from_the_response,
        test_jev_cache_does_not_read_the_cosine_cache,
        test_jev_cache_rejects_changed_evidence,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except AssertionError as exc:
            print(f"  FAIL  {test.__name__}: {exc}")
        except Exception as exc:
            print(f"  ERROR {test.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        sys.exit(1)
