"""robustness.py — Generate retrieval trajectories under changed conditions.

THREE CONDITIONS
----------------
A — Normal
    BM25 over the question's original context passages (~10 passages).

B — Increased Distractor Noise
    Add 20 real passages sampled from OTHER questions in the gold JSON.
    Verification: distractors must not contain required supporting sentences.
    This simulates a noisier retrieval pool without fabricating content.

C — Ranking Degradation
    After BM25 retrieval, randomly shuffle the top-K results with probability
    `perturbation_prob` per step, using a reproducible seed.
    BM25 scores are perturbed proportionally.
    Documents remain the same; only the ranking quality degrades.

EXPERIMENTAL DESIGN NOTE
-------------------------
The controller trained on Condition A is evaluated WITHOUT retraining on
Conditions B and C.  This tests whether the dual-stream controller generalises
to changed retrieval conditions, which is the core research question.

INTEGRITY RULES
---------------
- Distractor passages are real HotpotQA passages, not fabricated text.
- Distractors must not contain the required supporting sentences.
- Results are reported separately for each condition.
- Delta vs. Condition A is reported explicitly.
"""

from __future__ import annotations

import random
from typing import Any

from src.data_loader import HotpotRecord, get_supporting_sentences


# ---------------------------------------------------------------------------
# Condition B: Distractor injection
# ---------------------------------------------------------------------------
def sample_distractors(
    target_record: HotpotRecord,
    all_records: list[HotpotRecord],
    n_distractors: int = 20,
    seed: int = 42,
) -> list[tuple[str, list[str]]]:
    """Sample real passages from other questions as distractor documents.

    Args:
        target_record: The question being processed.
        all_records: All 100 HotpotQA records (to sample from).
        n_distractors: Number of extra passages to add.
        seed: Random seed for reproducibility.

    Returns:
        List of (title, [sentences]) tuples — the distractor passages.
        Guaranteed to NOT contain any required supporting sentence of the target.
    """
    rng = random.Random(seed + hash(target_record["_id"]) % 10000)

    # Build set of required supporting texts (normalised) to filter distractors.
    required_texts = {
        " ".join(text.strip().split()).lower()
        for _, _, text in get_supporting_sentences(target_record)
    }

    target_id = target_record["_id"]
    candidate_passages: list[tuple[str, list[str]]] = []

    for rec in all_records:
        if rec["_id"] == target_id:
            continue
        for title, sentences in rec["context"]:
            # Skip passages that accidentally contain a required supporting sentence.
            passage_lower = " ".join(
                " ".join(s.strip().split()).lower() for s in sentences
            )
            contains_required = any(rt in passage_lower for rt in required_texts if rt)
            if not contains_required:
                candidate_passages.append((title, sentences))

    if len(candidate_passages) < n_distractors:
        print(
            f"WARNING: Only {len(candidate_passages)} clean distractor passages "
            f"available for question {target_id} (requested {n_distractors})."
        )

    chosen = rng.sample(candidate_passages, min(n_distractors, len(candidate_passages)))
    return chosen


# ---------------------------------------------------------------------------
# Condition C: Ranking degradation
# ---------------------------------------------------------------------------
def perturb_ranking(
    retrieved_docs: list[dict[str, Any]],
    step: int,
    question_id: str,
    perturbation_prob: float = 0.3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Randomly shuffle retrieved documents to simulate degraded ranking.

    Args:
        retrieved_docs: List of retrieved doc dicts (with doc_id, score, etc.).
        step: Current retrieval loop index.
        question_id: Used to seed the RNG deterministically per question.
        perturbation_prob: Probability of shuffling this step.
        seed: Base random seed.

    Returns:
        Possibly shuffled list of doc dicts with perturbed scores.
    """
    # Deterministic seed per (question_id, step).
    rng = random.Random(seed + hash(question_id) % 100000 + step)

    if rng.random() >= perturbation_prob:
        return retrieved_docs  # No perturbation this step.

    shuffled = list(retrieved_docs)
    rng.shuffle(shuffled)

    # Perturb scores to reflect the new order: assign linearly decreasing
    # scores based on shuffled position.
    if shuffled:
        max_score = max(d["score"] for d in retrieved_docs) if retrieved_docs else 1.0
        for i, doc in enumerate(shuffled):
            fraction = (len(shuffled) - i) / len(shuffled)
            doc = dict(doc)
            doc["score"] = max_score * fraction
            shuffled[i] = doc

    return shuffled


# ---------------------------------------------------------------------------
# Condition names
# ---------------------------------------------------------------------------
CONDITIONS = {
    "normal": "Condition A: Normal BM25 retrieval",
    "distractor": "Condition B: +20 distractor passages",
    "ranking_degraded": "Condition C: Ranking degradation (p=0.3)",
}
