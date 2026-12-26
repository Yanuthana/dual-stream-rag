"""Generate development retrieval trajectories for the expanded HotpotQA splits.

This module reuses the frozen prototype retriever, query reformulation, and
retrieval-condition mechanisms. It does not change BM25 scoring, top-k, the
follow-up query strategy, or the maximum retrieval budget.

It records a richer trajectory than the prototype cache so later stopping
policies can be replayed offline. Ground-truth labels are stored separately
from runtime retrieval fields. Gold answers and supporting facts are used only
for experimental-condition construction (distractor filtering) and for labels.

The sealed fresh-test file is never loaded.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.data_loader import HotpotRecord, get_supporting_sentences, load_gold_json
from src.labels import compute_step_label
from src.ranking_degradation import (
    HISTORICAL_MECHANISM,
    apply_ranking_degradation,
)
from src.retriever import RetrievalSession, make_doc_id, parse_doc_id

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("normal", "distractor", "ranking_degraded")
RUNTIME_FORBIDDEN_KEYS = {
    "answer",
    "supporting_facts",
    "label",
    "labels",
    "supervision",
    "evidence_sufficient",
    "coverage_fraction",
    "gold_answer",
}
STREAM_B_RUNTIME_FIELDS = (
    "step",
    "query",
    "query_history",
    "retrieved_sentence_ids",
    "retrieved_document_titles",
    "bm25_scores",
    "candidate_ranking",
    "newly_retrieved_sentence_ids",
    "previously_retrieved_sentence_ids",
    "duplicate_retrieval_events",
    "accumulated_sentence_ids",
    "accumulated_evidence",
    "previously_accumulated_sentence_ids",
    "newly_added_sentence_ids",
    "retrieval_time_sec",
    "accumulation_time_sec",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_int(text: str) -> int:
    """Return a process-stable non-negative integer derived from text."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(path_value: str | Path, root: Path = ROOT) -> Path:
    path = Path(path_value)
    if not path.is_absolute():
        path = root / path
    return path


def assert_not_sealed(path: Path) -> None:
    if "sealed" in path.resolve().parts:
        raise PermissionError(
            f"Refusing to use sealed path {path}. Fresh-test questions are not "
            "available during development trajectory generation."
        )


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = resolve_path(config_path)
    cfg = load_yaml(path)
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    return cfg


def load_split_ids(manifest_path: Path) -> dict[str, list[str]]:
    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    ids = manifest["question_ids"]
    return {
        "train": list(ids["train"]),
        "validation": list(ids["validation"]),
        "test": list(ids["test"]),
    }


def load_development_records(cfg: dict[str, Any]) -> dict[str, list[HotpotRecord]]:
    """Load train and validation records. Never opens the sealed fresh test."""
    train_path = resolve_path(cfg["data"]["train_json"])
    val_path = resolve_path(cfg["data"]["validation_json"])
    sealed_path = resolve_path(cfg["data"]["sealed_fresh_test"])
    assert_not_sealed(train_path)
    assert_not_sealed(val_path)
    if sealed_path.exists() and "sealed" not in sealed_path.parts:
        raise RuntimeError("Configured fresh-test path is not under a sealed directory.")

    train = load_gold_json(train_path)
    validation = load_gold_json(val_path)
    split_ids = load_split_ids(resolve_path(cfg["data"]["split_manifest"]))

    _assert_split_membership(train, split_ids["train"], "train")
    _assert_split_membership(validation, split_ids["validation"], "validation")

    train_ids = {record["_id"] for record in train}
    val_ids = {record["_id"] for record in validation}
    test_ids = set(split_ids["test"])
    if train_ids & val_ids:
        raise RuntimeError("Training and validation question ids overlap.")
    if train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("A development split contains a fresh-test question id.")
    return {"train": train, "validation": validation, "test_ids": split_ids["test"]}


def _assert_split_membership(
    records: list[HotpotRecord],
    expected_ids: list[str],
    split_name: str,
) -> None:
    actual_ids = [record["_id"] for record in records]
    if actual_ids != expected_ids:
        raise RuntimeError(
            f"{split_name} records do not match the split manifest id order."
        )
    for record in records:
        stored = record.get("experimental_split")
        if stored != split_name:
            raise RuntimeError(
                f"Question {record['_id']} has experimental_split={stored!r}, "
                f"expected {split_name!r}."
            )


def select_pilot_records(
    train_records: list[HotpotRecord],
    n_bridge: int,
    n_comparison: int,
) -> list[HotpotRecord]:
    bridges = [record for record in train_records if record.get("type") == "bridge"]
    comparisons = [record for record in train_records if record.get("type") == "comparison"]
    if len(bridges) < n_bridge or len(comparisons) < n_comparison:
        raise RuntimeError("Not enough bridge or comparison questions for the pilot.")
    selected = bridges[:n_bridge] + comparisons[:n_comparison]
    selected_ids = {record["_id"] for record in selected}
    return [record for record in train_records if record["_id"] in selected_ids]


def sample_distractors_stable(
    target_record: HotpotRecord,
    pool_records: list[HotpotRecord],
    n_distractors: int = 20,
    seed: int = 42,
) -> list[tuple[str, list[str]]]:
    """Sample real passages from other questions in the same development split.

    Gold supporting sentences are used only to keep required evidence out of the
    injected distractor passages. They are not passed to the retriever.
    """
    rng = random.Random(seed + stable_int(target_record["_id"]) % 10000)
    required_texts = {
        " ".join(text.strip().split()).lower()
        for _, _, text in get_supporting_sentences(target_record)
    }
    target_id = target_record["_id"]
    used_titles = {title for title, _ in target_record["context"]}
    candidate_passages: list[tuple[str, list[str]]] = []

    for record in pool_records:
        if record["_id"] == target_id:
            continue
        for title, sentences in record["context"]:
            # Sentence ids are TITLE|||SENT_IDX. A colliding title would make two
            # different sentences share one identifier.
            if title in used_titles:
                continue
            passage_lower = " ".join(
                " ".join(sentence.strip().split()).lower() for sentence in sentences
            )
            contains_required = any(
                required in passage_lower for required in required_texts if required
            )
            if not contains_required:
                candidate_passages.append((title, sentences))

    if len(candidate_passages) < n_distractors:
        print(
            f"WARNING: Only {len(candidate_passages)} clean distractor passages "
            f"available for question {target_id} (requested {n_distractors})."
        )

    chosen: list[tuple[str, list[str]]] = []
    unused = list(candidate_passages)
    rng.shuffle(unused)
    for title, sentences in unused:
        if title in used_titles:
            continue
        chosen.append((title, sentences))
        used_titles.add(title)
        if len(chosen) == n_distractors:
            break
    return chosen


def perturb_ranking_stable(
    retrieved_docs: list[dict[str, Any]],
    step: int,
    question_id: str,
    perturbation_prob: float = 0.3,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], bool]:
    """Shuffle a step's top-k list with the prototype ranking-degradation rule."""
    rng = random.Random(seed + stable_int(question_id) % 100000 + step)
    if rng.random() >= perturbation_prob:
        return retrieved_docs, False

    shuffled = [dict(doc) for doc in retrieved_docs]
    rng.shuffle(shuffled)
    if shuffled:
        max_score = max(doc["score"] for doc in retrieved_docs) if retrieved_docs else 1.0
        for index, doc in enumerate(shuffled):
            fraction = (len(shuffled) - index) / len(shuffled)
            doc["score"] = max_score * fraction
            shuffled[index] = doc
    return shuffled, True


def rank_remaining_candidates(
    session: RetrievalSession,
    query: str,
    exclude_ids: set[str],
) -> list[dict[str, Any]]:
    """Return the BM25 ranking of every still-available sentence.

    This logs the candidate pool. The sentences actually retrieved remain the
    prototype top-k prefix of this ranking.
    """
    remaining = max(0, len(session._index._doc_ids) - len(exclude_ids))
    if remaining == 0:
        return []
    ranked = session._index.retrieve(query, top_k=remaining, exclude_ids=exclude_ids)
    candidates = []
    for rank, item in enumerate(ranked, start=1):
        candidates.append(
            {
                "rank": rank,
                "sentence_id": item["doc_id"],
                "title": item["title"],
                "sent_idx": item["sent_idx"],
                "bm25_score": item["score"],
            }
        )
    return candidates


def sentence_payload(item: dict[str, Any], rank: int | None = None) -> dict[str, Any]:
    original_score = item.get("bm25_score", item.get("score"))
    payload = {
        "sentence_id": item["doc_id"] if "doc_id" in item else item["sentence_id"],
        "title": item["title"],
        "sent_idx": item["sent_idx"],
        "text": item.get("text"),
        "bm25_score": original_score,
    }
    if rank is not None:
        payload["rank"] = rank
    if "ranking_score" in item:
        payload["ranking_score"] = item["ranking_score"]
    if "original_bm25_rank" in item:
        payload["original_bm25_rank"] = item["original_bm25_rank"]
    if "normalized_bm25_score" in item:
        payload["normalized_bm25_score"] = item["normalized_bm25_score"]
    return payload


def ranking_degradation_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    robustness = cfg.get("robustness", {})
    mechanism = robustness.get("ranking_mechanism", HISTORICAL_MECHANISM)
    return {
        "mechanism": mechanism,
        "mechanism_id": robustness.get("ranking_mechanism_id", mechanism),
        "seed": int(robustness.get("ranking_perturbation_seed", cfg.get("seed", 42))),
        "perturbation_prob": float(robustness.get("ranking_perturbation_prob", 0.3)),
        "pool_size": robustness.get("ranking_pool_size"),
        "noise_sigma": robustness.get("ranking_noise_sigma"),
        "preserve_original_bm25_scores": bool(
            robustness.get("preserve_original_bm25_scores", mechanism != HISTORICAL_MECHANISM)
        ),
    }


def retrieve_ranked_docs(
    session: RetrievalSession,
    query: str,
    exclude_ids: set[str],
) -> list[dict[str, Any]]:
    remaining = max(0, len(session._index._doc_ids) - len(exclude_ids))
    if remaining == 0:
        return []
    ranked = session._index.retrieve(query, top_k=remaining, exclude_ids=exclude_ids)
    docs = []
    for rank, item in enumerate(ranked, start=1):
        doc = dict(item)
        doc["bm25_score"] = float(item["score"])
        doc["original_bm25_rank"] = rank
        doc["ranking_score"] = float(item["score"])
        docs.append(doc)
    return docs


def candidates_from_ranked_docs(ranked_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for rank, item in enumerate(ranked_docs, start=1):
        payload = {
            "rank": rank,
            "sentence_id": item["doc_id"] if "doc_id" in item else item["sentence_id"],
            "title": item["title"],
            "sent_idx": item["sent_idx"],
            "bm25_score": float(item.get("bm25_score", item["score"])),
        }
        if "ranking_score" in item:
            payload["ranking_score"] = float(item["ranking_score"])
        candidates.append(payload)
    return candidates


def corpus_sentence_map(record: HotpotRecord, extra_passages: list[tuple[str, list[str]]] | None) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    passages = list(record["context"])
    if extra_passages:
        passages.extend(extra_passages)
    for title, sentences in passages:
        for sent_idx, text in enumerate(sentences):
            sentence_id = make_doc_id(title, sent_idx)
            mapping[sentence_id] = {
                "sentence_id": sentence_id,
                "title": title,
                "sent_idx": sent_idx,
                "text": text,
            }
    return mapping


def label_from_accumulated_ids(
    accumulated_ids: list[str],
    supporting_facts: list[list[Any]],
    context: list[list[Any]],
) -> dict[str, Any]:
    """Label sufficiency from retrieved sentence identifiers.

    A supporting fact is covered only when its (title, sentence_index) was
    actually retrieved. Document-title overlap alone is not treated as coverage.
    """
    context_map = {title: sentences for title, sentences in context}
    retrieved = set(accumulated_ids)
    covered: list[list[Any]] = []
    missing: list[list[Any]] = []
    invalid: list[list[Any]] = []

    for title, sent_idx in supporting_facts:
        sentences = context_map.get(title)
        fact = [title, int(sent_idx)]
        if sentences is None or int(sent_idx) < 0 or int(sent_idx) >= len(sentences):
            missing.append(fact)
            invalid.append(fact)
            continue
        sentence_id = make_doc_id(title, int(sent_idx))
        if sentence_id in retrieved:
            covered.append(fact)
        else:
            missing.append(fact)

    n_total = len(supporting_facts)
    coverage = (len(covered) / n_total) if n_total else 0.0
    sufficient = n_total > 0 and len(missing) == 0
    retrieved_titles = {parse_doc_id(sentence_id)[0] for sentence_id in accumulated_ids}
    supporting_titles = {title for title, _ in supporting_facts}
    document_titles_present = sorted(supporting_titles & retrieved_titles)

    return {
        "required_supporting_facts": n_total,
        "retrieved_supporting_facts": len(covered),
        "missing_supporting_facts": len(missing),
        "coverage_ratio": coverage,
        "evidence_sufficient": sufficient,
        "ground_truth_label": "STOP" if sufficient else "CONTINUE",
        "covered_facts": covered,
        "missing_facts": missing,
        "invalid_supporting_facts": invalid,
        "document_level_supporting_titles_present": document_titles_present,
        "document_level_coverage_is_not_sentence_coverage": True,
    }


def _contains_forbidden_runtime_keys(payload: Any) -> list[str]:
    found: list[str] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                if key in RUNTIME_FORBIDDEN_KEYS:
                    found.append(child_path)
                walk(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    walk(payload, "")
    return found


def generate_trajectory(
    record: HotpotRecord,
    *,
    split: str,
    condition: str,
    pool_records: list[HotpotRecord],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Generate one complete labelled trajectory without controller stopping."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown retrieval condition: {condition}")

    retrieval_cfg = cfg["retrieval"]
    robustness_cfg = cfg["robustness"]
    top_k = int(retrieval_cfg["top_k"])
    max_loops = int(retrieval_cfg["max_loops"])
    strategy = retrieval_cfg["followup_strategy"]
    spacy_model = retrieval_cfg["spacy_model"]
    seed = int(cfg["seed"])

    extra_passages = None
    condition_uses_gold = False
    injected_titles: list[str] = []
    ranking_settings = ranking_degradation_settings(cfg)
    if condition == "distractor":
        extra_passages = sample_distractors_stable(
            record,
            pool_records,
            n_distractors=int(robustness_cfg["distractor_n"]),
            seed=int(robustness_cfg["distractor_seed"]),
        )
        injected_titles = [title for title, _ in extra_passages]
        condition_uses_gold = True

    session = RetrievalSession(
        record,
        top_k=top_k,
        max_loops=max_loops,
        strategy=strategy,
        spacy_model=spacy_model,
        extra_passages=extra_passages,
    )
    sentence_lookup = corpus_sentence_map(record, extra_passages)
    expected_sentences = sum(len(sentences) for _, sentences in record["context"])
    if extra_passages:
        expected_sentences += sum(len(sentences) for _, sentences in extra_passages)
    if len(sentence_lookup) != expected_sentences:
        raise RuntimeError(
            f"Sentence-id collision in the retrieval corpus for {record['_id']}."
        )
    corpus_size = len(sentence_lookup)

    question = record["question"]
    seen_ids: set[str] = set()
    seen_entities: set[str] = set()
    accumulated_ids: list[str] = []
    accumulated_texts: list[str] = []
    query_history: list[str] = []
    runtime_steps: list[dict[str, Any]] = []
    supervision_steps: list[dict[str, Any]] = []
    original_bm25_rankings: list[list[dict[str, Any]]] = []
    current_query = question
    termination_reason = "budget_exhausted"
    failure: str | None = None
    trajectory_started = time.perf_counter()

    try:
        for step in range(max_loops):
            previously_accumulated = list(accumulated_ids)
            retrieve_started = time.perf_counter()
            ranking_meta: dict[str, Any] = {
                "mechanism": None,
                "mechanism_id": None,
                "ranking_perturbed": False,
                "pool_size_used": None,
                "n_candidates_available": 0,
            }
            use_improved_ranking = (
                condition == "ranking_degraded"
                and ranking_settings["mechanism"] != HISTORICAL_MECHANISM
            )
            original_bm25_candidates: list[dict[str, Any]] | None = None
            if use_improved_ranking:
                ranked_docs = retrieve_ranked_docs(session, current_query, seen_ids)
                original_bm25_candidates = candidates_from_ranked_docs(ranked_docs)
                retrieved, ranking_meta = apply_ranking_degradation(
                    ranked_docs,
                    mechanism=ranking_settings["mechanism"],
                    top_k=top_k,
                    question_id=record["_id"],
                    step=step,
                    seed=int(ranking_settings["seed"]),
                    mechanism_id=str(ranking_settings["mechanism_id"]),
                    pool_size=ranking_settings["pool_size"],
                    perturbation_prob=ranking_settings["perturbation_prob"],
                    noise_sigma=ranking_settings["noise_sigma"],
                )
                observed_ranking = ranking_meta.get("observed_ranking") or ranked_docs
                candidates = candidates_from_ranked_docs(observed_ranking)
                original_bm25_rankings.append(original_bm25_candidates or [])
            else:
                candidates = rank_remaining_candidates(session, current_query, seen_ids)
                retrieved = session._index.retrieve(
                    current_query, top_k=top_k, exclude_ids=seen_ids
                )
            retrieval_time = time.perf_counter() - retrieve_started

            if not retrieved:
                termination_reason = "environment_exhausted"
                break

            ranking_perturbed = False
            pre_perturbation_ids = [item["doc_id"] for item in retrieved]
            if use_improved_ranking:
                ranking_perturbed = bool(ranking_meta.get("ranking_perturbed"))
                pre_perturbation_ids = list(
                    ranking_meta.get("pre_perturbation_sentence_ids", pre_perturbation_ids)
                )
            else:
                expected_prefix = [item["sentence_id"] for item in candidates[: len(retrieved)]]
                actual_ids = [item["doc_id"] for item in retrieved]
                if expected_prefix != actual_ids:
                    raise RuntimeError(
                        f"Candidate ranking prefix does not match retrieved ids for "
                        f"{record['_id']} step {step}."
                    )
                if condition == "ranking_degraded":
                    retrieved, ranking_perturbed = perturb_ranking_stable(
                        retrieved,
                        step,
                        record["_id"],
                        perturbation_prob=float(robustness_cfg["ranking_perturbation_prob"]),
                        seed=int(robustness_cfg["ranking_perturbation_seed"]),
                    )

            accumulate_started = time.perf_counter()
            retrieved_payloads = [
                sentence_payload(item, rank=rank)
                for rank, item in enumerate(retrieved, start=1)
            ]
            retrieved_ids = [item["sentence_id"] for item in retrieved_payloads]
            newly_retrieved = []
            previously_retrieved = []
            seen_in_step: set[str] = set()
            for sentence_id in retrieved_ids:
                if sentence_id in seen_ids or sentence_id in seen_in_step:
                    previously_retrieved.append(sentence_id)
                else:
                    newly_retrieved.append(sentence_id)
                    seen_in_step.add(sentence_id)
            duplicate_events = list(previously_retrieved)

            for item in retrieved_payloads:
                sentence_id = item["sentence_id"]
                if sentence_id not in seen_ids:
                    accumulated_ids.append(sentence_id)
                    accumulated_texts.append(item["text"])
                    seen_ids.add(sentence_id)

            accumulated_sentences = []
            for order, sentence_id in enumerate(accumulated_ids):
                stored = sentence_lookup[sentence_id]
                accumulated_sentences.append(
                    {
                        "order": order,
                        "sentence_id": sentence_id,
                        "title": stored["title"],
                        "sent_idx": stored["sent_idx"],
                        "text": stored["text"],
                    }
                )
            accumulation_time = time.perf_counter() - accumulate_started

            query_history.append(current_query)
            remaining_after = corpus_size - len(seen_ids)
            step_runtime = {
                "step": step,
                "query": current_query,
                "query_history": list(query_history),
                "retrieved_sentences": retrieved_payloads,
                "retrieved_sentence_ids": retrieved_ids,
                "retrieved_document_titles": [item["title"] for item in retrieved_payloads],
                "retrieved_document_texts": [item["text"] for item in retrieved_payloads],
                "document_rankings": list(range(1, len(retrieved_payloads) + 1)),
                "bm25_scores": [item["bm25_score"] for item in retrieved_payloads],
                "original_bm25_scores": [item["bm25_score"] for item in retrieved_payloads],
                "ranking_scores": [
                    item.get("ranking_score", item["bm25_score"]) for item in retrieved_payloads
                ],
                "original_bm25_ranks": [
                    item.get("original_bm25_rank") for item in retrieved_payloads
                ],
                "pre_perturbation_sentence_ids": pre_perturbation_ids,
                "ranking_perturbed": ranking_perturbed,
                "ranking_mechanism": (
                    ranking_settings["mechanism"] if condition == "ranking_degraded" else None
                ),
                "ranking_mechanism_id": (
                    ranking_settings["mechanism_id"] if condition == "ranking_degraded" else None
                ),
                "ranking_pool_size_used": ranking_meta.get("pool_size_used"),
                "candidate_ranking": candidates,
                "n_candidates_available": len(candidates),
                "newly_retrieved_sentence_ids": newly_retrieved,
                "previously_retrieved_sentence_ids": previously_retrieved,
                "duplicate_retrieval_events": duplicate_events,
                "accumulated_sentence_ids": list(accumulated_ids),
                "accumulated_sentences": accumulated_sentences,
                "accumulated_evidence": " ".join(accumulated_texts),
                "accumulated_document_titles": [
                    sentence_lookup[sentence_id]["title"] for sentence_id in accumulated_ids
                ],
                "previously_accumulated_sentence_ids": previously_accumulated,
                "newly_added_sentence_ids": newly_retrieved,
                "evidence_ordering": list(accumulated_ids),
                "remaining_sentences_after_step": remaining_after,
                "retrieval_time_sec": retrieval_time,
                "accumulation_time_sec": accumulation_time,
                "error": None,
            }
            runtime_steps.append(step_runtime)

            id_label = label_from_accumulated_ids(
                accumulated_ids,
                record["supporting_facts"],
                record["context"],
            )
            substring_label = None
            if cfg.get("labelling", {}).get("record_prototype_substring_diagnostic", True):
                substring_label = compute_step_label(
                    step_runtime["accumulated_evidence"],
                    record["supporting_facts"],
                    record["context"],
                )
            first_sufficient = bool(
                id_label["evidence_sufficient"]
                and not any(prev["evidence_sufficient"] for prev in supervision_steps)
            )
            supervision_steps.append(
                {
                    "step": step,
                    **id_label,
                    "is_first_sufficient_state": first_sufficient,
                    "prototype_substring_label": substring_label,
                    "id_and_substring_labels_agree": (
                        None
                        if substring_label is None
                        else substring_label["evidence_sufficient"]
                        == id_label["evidence_sufficient"]
                    ),
                }
            )

            if strategy == "entity_augmented":
                current_query, seen_entities = session._index.entity_augmented_query(
                    question,
                    [item["text"] for item in retrieved_payloads],
                    seen_entities,
                )
        else:
            if runtime_steps and runtime_steps[-1]["remaining_sentences_after_step"] == 0:
                termination_reason = "environment_exhausted"
            else:
                termination_reason = "budget_exhausted"
    except Exception as exc:  # noqa: BLE001 — record and continue at the caller
        failure = f"{type(exc).__name__}: {exc}"
        termination_reason = "retrieval_failure"

    total_time = time.perf_counter() - trajectory_started
    sufficient_steps = [
        item["step"] for item in supervision_steps if item["evidence_sufficient"]
    ]
    first_sufficient_step = sufficient_steps[0] if sufficient_steps else None
    final_coverage = (
        supervision_steps[-1]["coverage_ratio"] if supervision_steps else 0.0
    )
    environment_exhausted = termination_reason == "environment_exhausted" or (
        bool(runtime_steps) and runtime_steps[-1]["remaining_sentences_after_step"] == 0
    )

    runtime = {
        "question": question,
        "question_type": record.get("type", "unknown"),
        "question_level": record.get("level"),
        "steps": runtime_steps,
        "n_steps": len(runtime_steps),
        "termination_reason": termination_reason,
        "corpus_sentence_count": corpus_size,
        "original_context_sentence_count": sum(len(sentences) for _, sentences in record["context"]),
        "retrieval_runtime_sec": total_time,
        "failure": failure,
    }
    forbidden = _contains_forbidden_runtime_keys(runtime)
    if forbidden:
        raise RuntimeError(
            f"Runtime trajectory for {record['_id']} contains supervision keys: {forbidden}"
        )

    supervision = {
        "answer": record["answer"],
        "supporting_facts": record["supporting_facts"],
        "required_supporting_facts": len(record["supporting_facts"]),
        "step_labels": supervision_steps,
        "sufficient_evidence_reached": first_sufficient_step is not None,
        "first_sufficient_step": first_sufficient_step,
        "final_coverage_ratio": final_coverage,
        "budget_exhausted": termination_reason == "budget_exhausted",
        "environment_exhausted": environment_exhausted,
        "forced_stop_from_budget": False,
        "label_definition": (
            "STOP if every annotated supporting (title, sentence_index) is present "
            "in the accumulated retrieved sentences; otherwise CONTINUE. Budget "
            "exhaustion is not treated as sufficiency."
        ),
    }

    return {
        "question_id": record["_id"],
        "split": split,
        "condition": condition,
        "retrieval_config_id": cfg["retrieval_config_id"],
        "random_seed": seed,
        "runtime": runtime,
        "experiment": {
            "condition": condition,
            "condition_uses_gold_for_environment": condition_uses_gold,
            "injected_distractor_titles": injected_titles,
            "n_injected_distractor_passages": len(injected_titles),
            "distractor_pool": robustness_cfg.get("distractor_pool") if condition == "distractor" else None,
            "top_k": top_k,
            "max_loops": max_loops,
            "followup_strategy": strategy,
            "controller_consulted": False,
            "stopped_on_sufficiency": False,
            "ranking_mechanism": (
                ranking_settings["mechanism"] if condition == "ranking_degraded" else None
            ),
            "ranking_mechanism_id": (
                ranking_settings["mechanism_id"] if condition == "ranking_degraded" else None
            ),
            "gold_used_for_ranking": False,
            "original_bm25_candidate_rankings": original_bm25_rankings or None,
        },
        "supervision": supervision,
    }


def trajectory_output_paths(cfg: dict[str, Any], split: str, condition: str) -> dict[str, Path]:
    root = resolve_path(cfg["outputs"]["root"])
    base = root / split / condition
    return {
        "trajectories": base / "trajectories.jsonl",
        "labels": base / "labels.jsonl",
        "checkpoint": base / "checkpoint.json",
        "failures": base / "failures.jsonl",
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def label_row_from_trajectory(trajectory: dict[str, Any]) -> dict[str, Any]:
    supervision = trajectory["supervision"]
    return {
        "question_id": trajectory["question_id"],
        "split": trajectory["split"],
        "condition": trajectory["condition"],
        "retrieval_config_id": trajectory["retrieval_config_id"],
        "required_supporting_facts": supervision["required_supporting_facts"],
        "sufficient_evidence_reached": supervision["sufficient_evidence_reached"],
        "first_sufficient_step": supervision["first_sufficient_step"],
        "final_coverage_ratio": supervision["final_coverage_ratio"],
        "budget_exhausted": supervision["budget_exhausted"],
        "environment_exhausted": supervision["environment_exhausted"],
        "forced_stop_from_budget": supervision["forced_stop_from_budget"],
        "step_labels": supervision["step_labels"],
        "supporting_facts": supervision["supporting_facts"],
        "answer": supervision["answer"],
    }


def completed_ids(path: Path) -> set[str]:
    return {row["question_id"] for row in load_jsonl(path)}


def generate_split_condition(
    records: list[HotpotRecord],
    *,
    split: str,
    condition: str,
    pool_records: list[HotpotRecord],
    cfg: dict[str, Any],
    resume: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    paths = trajectory_output_paths(cfg, split, condition)
    paths["trajectories"].parent.mkdir(parents=True, exist_ok=True)

    existing = load_jsonl(paths["trajectories"]) if resume else []
    if not resume:
        for key in ("trajectories", "labels", "failures"):
            if paths[key].exists():
                paths[key].unlink()
        existing = []

    done = {row["question_id"] for row in existing}
    expected_ids = [record["_id"] for record in records]
    unexpected = done - set(expected_ids)
    if unexpected:
        raise RuntimeError(
            f"{split}/{condition} cache contains ids outside the requested set: "
            f"{sorted(unexpected)[:5]}"
        )

    pending = [record for record in records if record["_id"] not in done]
    generated = 0
    failures = 0
    started = time.perf_counter()

    iterator: Iterable[HotpotRecord] = pending
    if show_progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(
                pending,
                desc=f"{split}/{condition}",
                unit="q",
            )
        except ImportError:
            iterator = pending

    checkpoint_every = int(cfg["outputs"].get("checkpoint_every", 25))
    for record in iterator:
        trajectory = generate_trajectory(
            record,
            split=split,
            condition=condition,
            pool_records=pool_records,
            cfg=cfg,
        )
        if trajectory["runtime"]["failure"]:
            failures += 1
            append_jsonl(
                paths["failures"],
                {
                    "question_id": record["_id"],
                    "split": split,
                    "condition": condition,
                    "error": trajectory["runtime"]["failure"],
                },
            )
        append_jsonl(paths["trajectories"], trajectory)
        append_jsonl(paths["labels"], label_row_from_trajectory(trajectory))
        generated += 1
        done.add(record["_id"])
        if generated % checkpoint_every == 0 or generated == len(pending):
            write_json(
                paths["checkpoint"],
                {
                    "split": split,
                    "condition": condition,
                    "retrieval_config_id": cfg["retrieval_config_id"],
                    "config_sha256": cfg["_config_sha256"],
                    "completed": len(done),
                    "expected": len(records),
                    "completed_ids": sorted(done),
                },
            )

    elapsed = time.perf_counter() - started
    return {
        "split": split,
        "condition": condition,
        "requested": len(records),
        "already_present": len(records) - len(pending),
        "generated_now": generated,
        "failures": failures,
        "elapsed_sec": elapsed,
        "output": str(paths["trajectories"]),
    }


def config_fingerprint(cfg: dict[str, Any]) -> str:
    payload = {
        "seed": cfg["seed"],
        "retrieval_config_id": cfg["retrieval_config_id"],
        "ranking_degradation_version": cfg.get("ranking_degradation_version"),
        "retrieval": cfg["retrieval"],
        "conditions": cfg["conditions"],
        "robustness": cfg["robustness"],
        "labelling": cfg["labelling"],
    }
    return sha256_text(json.dumps(payload, sort_keys=True))
