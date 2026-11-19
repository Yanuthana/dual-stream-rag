"""labels.py — Ground-truth stopping labels from HotpotQA supporting-fact annotations.

LABEL DEFINITION
----------------
For each retrieval step k, we ask:
  "Are ALL annotated supporting sentences present in the accumulated evidence?"

  evidence_sufficient[k] = True  iff  every (title, sent_idx) in supporting_facts
                                       is found verbatim in accumulated_evidence[k]

  evidence_sufficient[k] = False  otherwise.

IMPORTANT RESEARCH LIMITATION (document in all reports)
--------------------------------------------------------
This annotation-based label is a proxy for evidence sufficiency.  It is NOT a
guarantee that the question is correctly answerable, because:
  1. The annotated supporting sentences may not be the only valid evidence chain.
  2. A model might answer correctly with partial evidence, or fail with full evidence.
  3. The annotations were created by human annotators and may contain errors.

We use this label consistently across all controllers for fair comparison.

INTEGRITY RULE
--------------
Gold supporting-fact annotations MUST NOT be passed to Stream A, Stream B, or
the stopping controller during inference.  They are used ONLY for evaluation
and for building supervised training labels.
"""

from __future__ import annotations

from typing import Any


def _normalise(text: str) -> str:
    """Light normalisation for substring matching: strip and collapse whitespace."""
    return " ".join(text.strip().split())


def compute_step_label(
    accumulated_evidence: str,
    supporting_facts: list[list[Any]],
    context: list[list[Any]],
) -> dict[str, Any]:
    """Compute the ground-truth label for a single retrieval step.

    Args:
        accumulated_evidence: Concatenated text of all passages retrieved so far.
        supporting_facts: Record's supporting_facts field — list of [title, sent_idx].
        context: Record's context field — list of [title, [sent_0, sent_1, ...]].

    Returns:
        {
          "evidence_sufficient": bool,
          "covered_facts": [[title, sent_idx], ...],
          "missing_facts": [[title, sent_idx], ...],
          "coverage_fraction": float,   # 0.0 – 1.0
        }
    """
    # Build a lookup from title -> list[sentence_text].
    context_map: dict[str, list[str]] = {
        title: sentences for title, sentences in context
    }

    norm_evidence = _normalise(accumulated_evidence)

    covered: list[list[Any]] = []
    missing: list[list[Any]] = []

    for title, sent_idx in supporting_facts:
        sentences = context_map.get(title, [])
        if sent_idx < len(sentences):
            sent_text = _normalise(sentences[sent_idx])
            if sent_text and sent_text in norm_evidence:
                covered.append([title, sent_idx])
            else:
                missing.append([title, sent_idx])
        else:
            # Annotation error — treat as missing.
            missing.append([title, sent_idx])

    n_total = len(supporting_facts)
    coverage = len(covered) / n_total if n_total > 0 else 1.0

    return {
        "evidence_sufficient": len(missing) == 0 and n_total > 0,
        "covered_facts": covered,
        "missing_facts": missing,
        "coverage_fraction": coverage,
    }


def label_trajectory(
    trajectory: list[dict[str, Any]],
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Attach ground-truth labels to every step of a retrieval trajectory.

    Args:
        trajectory: Output of RetrievalSession.run() — list of step dicts.
        record: The HotpotQA record (provides supporting_facts and context).

    Returns:
        Augmented trajectory: same list with each step dict extended by
        "label" (the dict returned by compute_step_label).
    """
    supporting_facts = record["supporting_facts"]
    context = record["context"]
    labelled: list[dict[str, Any]] = []

    for step_dict in trajectory:
        label = compute_step_label(
            step_dict["accumulated_evidence"],
            supporting_facts,
            context,
        )
        augmented = dict(step_dict)
        augmented["label"] = label
        labelled.append(augmented)

    return labelled


def find_earliest_sufficient_step(
    labelled_trajectory: list[dict[str, Any]],
) -> int | None:
    """Return the index (0-based) of the first step where evidence is sufficient.

    Args:
        labelled_trajectory: Output of label_trajectory().

    Returns:
        Step index (0-based), or None if evidence was never sufficient.
    """
    for step_dict in labelled_trajectory:
        if step_dict["label"]["evidence_sufficient"]:
            return step_dict["step"]
    return None


def coverage_at_step(
    labelled_trajectory: list[dict[str, Any]],
    step: int,
) -> float:
    """Return the coverage fraction at a specific step (0-based).

    Args:
        labelled_trajectory: Output of label_trajectory().
        step: The step index to query.

    Returns:
        Coverage fraction (0.0 – 1.0), or 0.0 if step not found.
    """
    for sd in labelled_trajectory:
        if sd["step"] == step:
            return sd["label"]["coverage_fraction"]
    return 0.0
