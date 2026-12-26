"""Reproducible ranking-degradation mechanisms for development retrieval.

These mechanisms change which sentences a weaker ranker would return. They do
not use gold answers or supporting facts, and they do not inject distractor
passages. Original BM25 scores remain attached to every candidate so ranking
scores and relevance scores stay distinguishable.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any


HISTORICAL_MECHANISM = "topk_shuffle"
POOL_SHUFFLE_MECHANISM = "candidate_pool_shuffle"
SCORE_NOISE_MECHANISM = "bm25_score_noise"
SUPPORTED_MECHANISMS = (
    HISTORICAL_MECHANISM,
    POOL_SHUFFLE_MECHANISM,
    SCORE_NOISE_MECHANISM,
)


def stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def mechanism_rng(
    *,
    seed: int,
    mechanism_id: str,
    question_id: str,
    step: int,
) -> random.Random:
    token = f"{seed}:{mechanism_id}:{question_id}:{step}"
    return random.Random(stable_int(token))


def _copy_docs(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [dict(doc) for doc in docs]


def _original_score(doc: dict[str, Any]) -> float:
    if "bm25_score" in doc and doc["bm25_score"] is not None:
        return float(doc["bm25_score"])
    return float(doc.get("score", 0.0))


def attach_original_scores(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attached = []
    for rank, doc in enumerate(docs, start=1):
        item = dict(doc)
        score = _original_score(item)
        item["bm25_score"] = score
        item["score"] = score
        item["original_bm25_rank"] = item.get("original_bm25_rank", rank)
        item["ranking_score"] = float(item.get("ranking_score", score))
        attached.append(item)
    return attached


def select_topk(docs: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    if top_k <= 0:
        return []
    return _copy_docs(docs[: min(top_k, len(docs))])


def apply_candidate_pool_shuffle(
    ranked_docs: list[dict[str, Any]],
    *,
    top_k: int,
    pool_size: int,
    perturbation_prob: float,
    question_id: str,
    step: int,
    seed: int,
    mechanism_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shuffle a BM25 candidate pool, then select the top-k sentences.

    If fewer unseen sentences remain than ``pool_size``, the entire remaining
    list is used. Original BM25 scores are preserved on every returned item.
    """
    ranked = attach_original_scores(ranked_docs)
    pool_n = min(max(pool_size, 0), len(ranked))
    pool = _copy_docs(ranked[:pool_n])
    rng = mechanism_rng(
        seed=seed,
        mechanism_id=mechanism_id,
        question_id=question_id,
        step=step,
    )
    perturbed = False
    if pool and rng.random() < perturbation_prob:
        rng.shuffle(pool)
        perturbed = True
        for rank, doc in enumerate(pool, start=1):
            doc["ranking_score"] = float(pool_n - rank + 1)
            doc["perturbed_pool_rank"] = rank
    retrieved = select_topk(pool, top_k)
    metadata = {
        "mechanism": POOL_SHUFFLE_MECHANISM,
        "mechanism_id": mechanism_id,
        "ranking_perturbed": perturbed,
        "requested_pool_size": pool_size,
        "pool_size_used": pool_n,
        "n_candidates_available": len(ranked),
        "pre_perturbation_sentence_ids": [
            doc.get("doc_id", doc.get("sentence_id")) for doc in ranked[: min(top_k, len(ranked))]
        ],
        "pool_sentence_ids": [
            doc.get("doc_id", doc.get("sentence_id")) for doc in ranked[:pool_n]
        ],
        "observed_ranking": pool + _copy_docs(ranked[pool_n:]),
    }
    return retrieved, metadata


def minmax_normalize(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if high <= low:
        return [1.0 for _ in scores]
    scale = high - low
    return [(score - low) / scale for score in scores]


def apply_bm25_score_noise(
    ranked_docs: list[dict[str, Any]],
    *,
    top_k: int,
    noise_sigma: float,
    question_id: str,
    step: int,
    seed: int,
    mechanism_id: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Add seeded Gaussian noise to min-max normalised BM25 scores.

    Noise is applied to every remaining unseen candidate. Ranking then uses the
    perturbed scores. Original BM25 scores are left unchanged.
    """
    ranked = attach_original_scores(ranked_docs)
    original_scores = [_original_score(doc) for doc in ranked]
    normalized = minmax_normalize(original_scores)
    rng = mechanism_rng(
        seed=seed,
        mechanism_id=mechanism_id,
        question_id=question_id,
        step=step,
    )
    noisy_docs = []
    for doc, norm_score in zip(ranked, normalized):
        item = dict(doc)
        noise = rng.gauss(0.0, noise_sigma) if noise_sigma > 0 else 0.0
        item["normalized_bm25_score"] = float(norm_score)
        item["score_noise"] = float(noise)
        item["ranking_score"] = float(norm_score + noise)
        noisy_docs.append(item)

    noisy_docs.sort(
        key=lambda item: (
            -float(item["ranking_score"]),
            -float(item["bm25_score"]),
            str(item.get("doc_id", item.get("sentence_id"))),
        )
    )
    retrieved = select_topk(noisy_docs, top_k)
    original_topk = [
        doc.get("doc_id", doc.get("sentence_id")) for doc in ranked[: min(top_k, len(ranked))]
    ]
    retrieved_ids = [doc.get("doc_id", doc.get("sentence_id")) for doc in retrieved]
    metadata = {
        "mechanism": SCORE_NOISE_MECHANISM,
        "mechanism_id": mechanism_id,
        "ranking_perturbed": retrieved_ids != original_topk,
        "noise_sigma": noise_sigma,
        "score_normalization": "minmax_remaining_candidates",
        "n_candidates_available": len(ranked),
        "pool_size_used": len(ranked),
        "pre_perturbation_sentence_ids": original_topk,
        "perturbed_candidate_ids": [
            doc.get("doc_id", doc.get("sentence_id")) for doc in noisy_docs
        ],
        "observed_ranking": noisy_docs,
    }
    return retrieved, metadata


def apply_ranking_degradation(
    ranked_docs: list[dict[str, Any]],
    *,
    mechanism: str,
    top_k: int,
    question_id: str,
    step: int,
    seed: int,
    mechanism_id: str,
    pool_size: int | None = None,
    perturbation_prob: float | None = None,
    noise_sigma: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if mechanism == POOL_SHUFFLE_MECHANISM:
        if pool_size is None or perturbation_prob is None:
            raise ValueError("candidate_pool_shuffle requires pool_size and perturbation_prob")
        return apply_candidate_pool_shuffle(
            ranked_docs,
            top_k=top_k,
            pool_size=int(pool_size),
            perturbation_prob=float(perturbation_prob),
            question_id=question_id,
            step=step,
            seed=seed,
            mechanism_id=mechanism_id,
        )
    if mechanism == SCORE_NOISE_MECHANISM:
        if noise_sigma is None:
            raise ValueError("bm25_score_noise requires noise_sigma")
        return apply_bm25_score_noise(
            ranked_docs,
            top_k=top_k,
            noise_sigma=float(noise_sigma),
            question_id=question_id,
            step=step,
            seed=seed,
            mechanism_id=mechanism_id,
        )
    raise ValueError(f"Unsupported ranking-degradation mechanism: {mechanism}")
