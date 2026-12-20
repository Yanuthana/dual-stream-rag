"""Tests for expanded-split sampling rules and the sealed-test guard.

These tests use synthetic rows. They do not read the fresh-test questions.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import load_gold_json
from src.dataset_expansion import (
    jaccard,
    normalise_question,
    reuse_role,
    take_from_shuffled,
    token_set,
)


def test_normalise_question_ignores_case_and_punctuation():
    assert normalise_question("  Were Scott, and Ed, the same? ") == "were scott and ed the same"


def test_jaccard_is_one_for_the_same_tokens():
    tokens = token_set("alpha beta gamma")
    assert jaccard(tokens, tokens) == 1.0
    assert jaccard(tokens, token_set("alpha other")) < 0.5


def test_previously_evaluated_test_questions_are_not_reused():
    assert reuse_role(
        in_n100_train=False,
        in_n100_val=False,
        in_n100_test=True,
        in_n200_val=False,
        in_n200_test=False,
    ) == "quarantined"
    assert reuse_role(
        in_n100_train=False,
        in_n100_val=False,
        in_n100_test=False,
        in_n200_val=False,
        in_n200_test=True,
    ) == "quarantined"


def test_validation_questions_stay_in_validation_and_training_questions_stay_in_training():
    assert reuse_role(
        in_n100_train=False,
        in_n100_val=True,
        in_n100_test=False,
        in_n200_val=False,
        in_n200_test=False,
    ) == "validation"
    assert reuse_role(
        in_n100_train=True,
        in_n100_val=False,
        in_n100_test=False,
        in_n200_val=False,
        in_n200_test=False,
    ) == "train"


def test_exact_and_near_duplicates_are_skipped():
    shared = " ".join(f"token{i}" for i in range(20))
    rows = [
        {"id": "keep-me", "normalised": shared},
        {"id": "exact-copy", "normalised": shared},
        {"id": "near-copy", "normalised": shared + " extra"},
        {"id": "next", "normalised": "completely different comparison of two rivers"},
    ]
    accepted, exact, near = take_from_shuffled(
        rows,
        need=2,
        blocked_norms=set(),
        blocked_tokens=[],
        threshold=0.92,
    )
    assert [row["id"] for row in accepted] == ["keep-me", "next"]
    assert exact == 1
    assert near == 1


def test_sealed_directory_is_refused_without_an_explicit_flag():
    with tempfile.TemporaryDirectory() as temporary:
        sealed = Path(temporary) / "sealed"
        sealed.mkdir()
        path = sealed / "fresh_test.json"
        path.write_text(json.dumps([{"_id": "q", "question": "Q"}]), encoding="utf-8")
        try:
            load_gold_json(path)
        except PermissionError:
            refused = True
        else:
            refused = False
        loaded = load_gold_json(path, allow_sealed=True)
    assert refused
    assert loaded[0]["_id"] == "q"


if __name__ == "__main__":
    tests = [
        test_normalise_question_ignores_case_and_punctuation,
        test_jaccard_is_one_for_the_same_tokens,
        test_previously_evaluated_test_questions_are_not_reused,
        test_validation_questions_stay_in_validation_and_training_questions_stay_in_training,
        test_exact_and_near_duplicates_are_skipped,
        test_sealed_directory_is_refused_without_an_explicit_flag,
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
            print(f"  ERROR {test.__name__}: {exc}")
    print(f"\n{passed}/{len(tests)} tests passed.")
    if passed != len(tests):
        raise SystemExit(1)
