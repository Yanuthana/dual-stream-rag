"""Error rows grounded in coverage labels, scores, and missing supporting facts."""

from __future__ import annotations

from typing import Any

from stream_a_eval.constants import HIGH_SIMILARITY_SCORE


def error_rows(
    predictions: list[dict[str, Any]],
    *,
    eval_split: str,
) -> list[dict[str, Any]]:
    """Build the error-analysis table for one evaluation split."""
    rows: list[dict[str, Any]] = []
    scoped = [row for row in predictions if row["split"] == eval_split]
    for row in scoped:
        for category in _categories(row):
            rows.append(
                {
                    "question_id": row["question_id"],
                    "retrieval_step": row["retrieval_step"],
                    "model": row["model"],
                    "category": category,
                    "question": row["question"],
                    "evidence": row["evidence"],
                    "evidence_ids": row["evidence_ids"],
                    "ground_truth_coverage_label": row["ground_truth_coverage_label"],
                    "predicted_label": row.get("predicted_label") or "",
                    "raw_score": row.get("raw_score"),
                    "model_output": _model_output(row),
                    "missing_facts": row.get("missing_facts"),
                    "explanation": _explain(row, category),
                }
            )
    rows.sort(key=lambda item: (item["category"], item["model"], item["question_id"], item["retrieval_step"]))
    return rows


def _categories(row: dict[str, Any]) -> list[str]:
    truth = row["ground_truth_coverage_label"]
    pred = row.get("predicted_label")
    categories: list[str] = []
    if pred == "SUFFICIENT" and truth == "INSUFFICIENT":
        categories.append("false_sufficient")
    if pred == "INSUFFICIENT" and truth == "SUFFICIENT":
        categories.append("false_insufficient")
    score = row.get("raw_score")
    if (
        row["model"] == "minilm"
        and truth == "INSUFFICIENT"
        and score is not None
        and score >= HIGH_SIMILARITY_SCORE
    ):
        categories.append("minilm_high_similarity_incomplete")
    if row["model"] in {"deberta_oracle", "deberta_non_oracle"} and _nli_incorrect(row):
        categories.append("nli_incorrect_entailment")
    if row["model"] == "qwen" and (row.get("error") or (pred and pred != truth)):
        categories.append("qwen_incorrect_or_invalid")
    return categories


def _nli_incorrect(row: dict[str, Any]) -> bool:
    if row.get("error"):
        return True
    truth = row["ground_truth_coverage_label"]
    pred = row.get("predicted_label")
    entailment = row.get("entailment")
    if pred == "SUFFICIENT" and truth == "INSUFFICIENT":
        return True
    if pred == "INSUFFICIENT" and truth == "SUFFICIENT":
        return True
    if entailment is not None and entailment >= 0.5 and truth == "INSUFFICIENT":
        return True
    return False


def _model_output(row: dict[str, Any]) -> str:
    if row["model"] == "qwen":
        return row.get("raw_output") or ""
    parts = []
    if row.get("hypothesis"):
        parts.append(f"hypothesis: {row['hypothesis']}")
    if row.get("candidate_answer"):
        parts.append(f"candidate: {row['candidate_answer']}")
    if row.get("entailment") is not None:
        parts.append(
            "entailment={:.3f} contradiction={:.3f} neutral={:.3f}".format(
                row["entailment"], row["contradiction"], row["neutral"]
            )
        )
    if row.get("raw_score") is not None and row["model"] == "minilm":
        parts.append(f"normalised_cosine={row['raw_score']:.3f}")
    if row.get("error"):
        parts.append(f"error={row['error']}")
    return " | ".join(parts)


def _explain(row: dict[str, Any], category: str) -> str:
    truth = row["ground_truth_coverage_label"]
    missing = row.get("missing_facts") or []
    covered = row.get("covered_facts") or []
    if truth == "INSUFFICIENT":
        coverage = (
            "The coverage label is INSUFFICIENT because these annotated supporting "
            f"facts are absent from the accumulated evidence: {missing}."
        )
    else:
        coverage = (
            "The coverage label is SUFFICIENT because every annotated supporting "
            f"fact is present: {covered}."
        )
    model = row["model"]
    pred = row.get("predicted_label") or "no label"
    detail = f"{model} predicted {pred}."
    if category == "minilm_high_similarity_incomplete":
        detail = (
            f"MiniLM normalised cosine is {row['raw_score']:.3f}, which is topical "
            "similarity on evidence that is still missing at least one supporting fact."
        )
    elif category == "nli_incorrect_entailment" and row.get("hypothesis"):
        detail = (
            f"{detail} Oracle or candidate hypothesis: {row['hypothesis']} "
            f"Entailment={row.get('entailment')}, contradiction={row.get('contradiction')}, "
            f"neutral={row.get('neutral')}."
        )
    elif category == "qwen_incorrect_or_invalid":
        if row.get("error"):
            detail = (
                f"Qwen output was invalid ({row['error']}) and was not mapped to "
                f"SUFFICIENT. Raw output: {row.get('raw_output')!r}."
            )
        else:
            detail = (
                f"{detail} Raw output: {row.get('raw_output')!r}. "
                "UNCERTAIN is kept as its own label and is not counted as SUFFICIENT."
            )
    if row.get("truncation_hides_support"):
        coverage += (
            " The shared 2048-character evidence prefix omits at least one supporting "
            "sentence that is present in the full accumulated evidence."
        )
    return f"{coverage} {detail}"
