"""Unit tests for Stream A label mapping, metrics, parsing, and hypotheses.

These tests use synthetic inputs. They do not load MiniLM, DeBERTa, or Qwen.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

POC = Path(__file__).resolve().parents[3]
EXP = POC / "experiments" / "stream_a_comparison"
sys.path.insert(0, str(POC))
sys.path.insert(0, str(EXP))

from src.labels import compute_step_label  # noqa: E402

from stream_a_eval.adapters import (  # noqa: E402
    DebertaNLIScorer,
    MiniLMScorer,
    QwenSufficiencyScorer,
    softmax_labels,
)
from stream_a_eval.candidates import candidate_answers  # noqa: E402
from stream_a_eval.examples import (  # noqa: E402
    EvidenceExample,
    _assert_question_splits,
    assign_split,
    truncation_hides_support,
)
from stream_a_eval.hypothesis import build_hypothesis, load_spacy  # noqa: E402
from stream_a_eval.metrics import (  # noqa: E402
    classification_summary,
    coverage_name,
    false_sufficient_rate,
)
from stream_a_eval.parsing import parse_sufficiency_output  # noqa: E402
from stream_a_eval.threshold import select_threshold  # noqa: E402


def test_coverage_name_matches_supporting_fact_label():
    context = [
        ["Passage A", ["Albert was born in 1879.", "He won the Nobel Prize."]],
        ["Passage B", ["Marie was born in Poland."]],
    ]
    facts = [["Passage A", 0], ["Passage B", 0]]
    partial = compute_step_label("Albert was born in 1879.", facts, context)
    complete = compute_step_label(
        "Albert was born in 1879. Marie was born in Poland.",
        facts,
        context,
    )
    assert partial["evidence_sufficient"] is False
    assert complete["evidence_sufficient"] is True
    assert coverage_name(partial["evidence_sufficient"]) == "INSUFFICIENT"
    assert coverage_name(complete["evidence_sufficient"]) == "SUFFICIENT"


def test_question_splits_stay_together():
    splits = {"train": ["a", "b"], "val": ["c"], "test": ["d"]}
    assert assign_split("b", splits) == "train"
    assert assign_split("d", splits) == "test"
    try:
        assign_split("a", {"train": ["a"], "val": ["a"], "test": []})
    except ValueError:
        pass
    else:
        raise AssertionError("overlapping question ids should be rejected")

    def example(step: int, split: str) -> EvidenceExample:
        return EvidenceExample(
            question_id="q1",
            retrieval_step=step,
            split=split,
            question="Q?",
            question_type="bridge",
            gold_answer="A",
            evidence="e",
            evidence_ids="t|0",
            coverage_label="INSUFFICIENT",
            missing_facts=[],
            covered_facts=[],
            coverage_fraction=0.0,
            truncation_hides_support=False,
        )

    _assert_question_splits([example(0, "train"), example(1, "train")])
    try:
        _assert_question_splits([example(0, "train"), example(1, "test")])
    except ValueError:
        pass
    else:
        raise AssertionError("mixed splits for one question should be rejected")


def test_truncation_flag_uses_retrieved_support_only():
    full = "Alpha sentence. Beta supporting sentence."
    prefix = "Alpha sentence."
    assert truncation_hides_support(full, prefix, ["Beta supporting sentence."])
    assert not truncation_hides_support(full, full, ["Beta supporting sentence."])
    assert not truncation_hides_support(full, prefix, ["Never retrieved."])


def test_false_sufficient_rate_ignores_uncertain():
    y_true = ["INSUFFICIENT", "INSUFFICIENT", "SUFFICIENT"]
    y_pred = ["UNCERTAIN", "SUFFICIENT", "INSUFFICIENT"]
    assert false_sufficient_rate(y_true, y_pred) == 0.5
    summary = classification_summary(y_true, y_pred, view="stop_continue")
    assert summary["false_sufficient_rate"] == 0.5
    categorical = classification_summary(y_true, y_pred, view="categorical")
    # UNCERTAIN is not a correct INSUFFICIENT prediction.
    assert categorical["insufficient_f1"] < summary["insufficient_f1"]


def test_invalid_prediction_is_not_sufficient():
    summary = classification_summary(
        ["INSUFFICIENT", "SUFFICIENT"],
        [None, "SUFFICIENT"],
        view="stop_continue",
    )
    assert summary["false_sufficient_rate"] == 0.0
    assert summary["sufficient_recall"] == 1.0


def test_threshold_prefers_low_false_sufficient_rate():
    scores = [0.60] * 5 + [0.55] * 5
    labels = ["INSUFFICIENT"] * 5 + ["SUFFICIENT"] * 5
    result = select_threshold(scores, labels)
    assert result["threshold"] >= 0.65
    assert result["validation_false_sufficient_rate"] <= 0.25
    best_f1 = max(result["sweep"], key=lambda row: row["sufficient_f1"])
    assert best_f1["false_sufficient_rate"] > 0.25
    assert best_f1["threshold"] < result["threshold"]
    assert "y_test" not in inspect.signature(select_threshold).parameters


def test_softmax_uses_label_map_not_index_two():
    # entailment is index 1 for nli-deberta-v3-small, not the MNLI default of 2.
    probs = softmax_labels(
        [0.0, 5.0, 0.0],
        {"contradiction": 0, "entailment": 1, "neutral": 2},
    )
    assert probs["entailment"] > probs["contradiction"]
    assert probs["entailment"] > probs["neutral"]
    assert abs(sum(probs.values()) - 1.0) < 1e-6


def test_qwen_parser_accepts_json_and_rejects_prose():
    assert parse_sufficiency_output('{"label": "SUFFICIENT"}') == ("SUFFICIENT", None)
    assert parse_sufficiency_output('  {"label": "insufficient"} ') == ("INSUFFICIENT", None)
    assert parse_sufficiency_output('```json\n{"label": "UNCERTAIN"}\n```') == ("UNCERTAIN", None)
    assert parse_sufficiency_output("SUFFICIENT") == ("SUFFICIENT", None)
    label, error = parse_sufficiency_output("The evidence is SUFFICIENT for the question.")
    assert label is None
    assert error == "unparseable"
    label, error = parse_sufficiency_output('{"label": "MAYBE"}')
    assert label is None
    assert error.startswith("invalid_label")
    label, error = parse_sufficiency_output('{"label": "SUFFICIENT"} {"label": "INSUFFICIENT"}')
    assert label is None
    assert error == "multiple_json_objects"
    assert parse_sufficiency_output("") == (None, "empty_output")


def test_hypothesis_conversion_is_not_concatenation():
    nlp = load_spacy()
    cases = [
        (
            "What country are both Dafeng District and Jixi in?",
            "China",
            "Both Dafeng District and Jixi are in China.",
        ),
        (
            "Black Book starred the actress and writer of what heritage?",
            "Dutch",
            "Dutch heritage",
        ),
        (
            "Which actor does American Beauty and American Beauty have in common?",
            "Kevin Spacey",
            "have Kevin Spacey in common",
        ),
        (
            "Between Greyia and Calibanus, which genus contains more species?",
            "Greyia",
            "Greyia contains more species",
        ),
        (
            "In what year was the composer of \"Anthem\" born?",
            "1943",
            "was born in 1943",
        ),
    ]
    for question, answer, expected in cases:
        result = build_hypothesis(question, answer, nlp)
        assert result.constructed, (question, result.reason)
        assert result.hypothesis is not None
        assert expected in result.hypothesis
        assert "?" not in result.hypothesis
        naive = f"{question.rstrip(' ?')} {answer}".lower()
        assert result.hypothesis.lower().strip(".") != naive

    yes = build_hypothesis(
        "Did John Updike and Tom Clancy both publish more than 15 bestselling novels?",
        "yes",
        nlp,
    )
    assert yes.constructed and yes.hypothesis is not None
    assert "did publish" in yes.hypothesis.lower()
    assert "not publish" not in yes.hypothesis.lower()

    no = build_hypothesis(
        "Are Phlebodium and Pieris both species of ferns?",
        "no",
        nlp,
    )
    assert no.constructed and no.hypothesis is not None
    assert " not " in f" {no.hypothesis.lower()} "

    unsupported = build_hypothesis(
        "What where both Hawker Hurricane and No. 1455 Flight apart of?",
        "Royal Air Force",
        nlp,
    )
    assert not unsupported.constructed
    assert unsupported.hypothesis is None

    empty = build_hypothesis("Which film won?", "", nlp)
    assert not empty.constructed


def test_candidates_do_not_require_a_gold_answer():
    assert "answer" not in inspect.signature(candidate_answers).parameters
    assert "gold_answer" not in inspect.signature(MiniLMScorer.score_one).parameters
    assert "gold_answer" not in inspect.signature(QwenSufficiencyScorer.score_one).parameters
    assert "gold_answer" not in inspect.signature(DebertaNLIScorer.score_non_oracle).parameters
    assert "gold_answer" in inspect.signature(DebertaNLIScorer.score_oracle).parameters
    nlp = load_spacy()
    candidates = candidate_answers(
        "Greyia is a genus of three species. Calibanus is a genus of two species. Mexico is dry.",
        "Between Greyia and Calibanus, which genus contains more species?",
        nlp,
        limit=4,
    )
    lowered = [item.lower() for item in candidates]
    assert "greyia" in lowered or "calibanus" in lowered


if __name__ == "__main__":
    tests = [
        test_coverage_name_matches_supporting_fact_label,
        test_question_splits_stay_together,
        test_truncation_flag_uses_retrieved_support_only,
        test_false_sufficient_rate_ignores_uncertain,
        test_invalid_prediction_is_not_sufficient,
        test_threshold_prefers_low_false_sufficient_rate,
        test_softmax_uses_label_map_not_index_two,
        test_qwen_parser_accepts_json_and_rejects_prose,
        test_hypothesis_conversion_is_not_concatenation,
        test_candidates_do_not_require_a_gold_answer,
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
