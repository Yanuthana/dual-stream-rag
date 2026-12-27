"""Full candidate Stream B features for Step 6 feasibility experiments.

This module extends the Step 5 extractor with the additional candidate
families required for feature selection. It does not train a controller.

Features at retrieval step t use only the question, the current query,
retrieved sentences, accumulated evidence, original BM25 scores, and earlier
runtime observations. Gold answers, supporting facts, STOP/CONTINUE labels,
future steps, and retrieval-condition names are never used as inputs.

The Step 5 extractor remains in src/stream_b_features.py.
The historical prototype remains in src/trajectory_features.py.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.development_trajectories import assert_not_sealed, resolve_path, sha256_file
from src.stream_b_features import (
    LinguisticCache,
    _UnionFind,
    _finite,
    bm25_statistics,
    find_forbidden_keys,
    jaccard,
    original_bm25_scores,
)

ROOT = Path(__file__).resolve().parents[1]

FULL_RUNTIME_STEP_FIELDS = (
    "step",
    "query",
    "retrieved_document_texts",
    "retrieved_document_titles",
    "retrieved_sentence_ids",
    "newly_added_sentence_ids",
    "accumulated_sentences",
    "accumulated_evidence",
    "accumulated_sentence_ids",
    "accumulated_document_titles",
    "bm25_scores",
    "original_bm25_scores",
    "remaining_sentences_after_step",
)

FEATURE_GROUPS: dict[str, str] = {
    # F. Retrieval step and volume
    "retrieval_step": "F_step_volume",
    "n_unique_sentences": "F_step_volume",
    "n_new_sentences": "F_step_volume",
    "n_unique_titles": "F_step_volume",
    "n_new_titles": "F_step_volume",
    "accum_evidence_chars": "F_step_volume",
    "accum_evidence_chars_delta": "F_step_volume",
    "remaining_unseen_sentences": "F_step_volume",
    "query_changed": "F_step_volume",
    # A. Entity progression
    "entity_new_count": "A_entity",
    "entity_accum_unique_count": "A_entity",
    "entity_new_ratio": "A_entity",
    "entity_overlap_consecutive": "A_entity",
    "entity_repeat_ratio": "A_entity",
    "question_entity_coverage": "A_entity",
    "question_has_entities": "A_entity",
    "unresolved_question_entity_count": "A_entity",
    "unresolved_question_entity_ratio": "A_entity",
    # B. Semantic novelty
    "tfidf_novelty_mean": "B_semantic_novelty",
    "tfidf_max_similarity_to_previous": "B_semantic_novelty",
    "tfidf_question_evidence_similarity": "B_semantic_novelty",
    "tfidf_question_evidence_delta": "B_semantic_novelty",
    "lexical_jaccard_novelty": "B_semantic_novelty",
    "content_word_new_count": "B_semantic_novelty",
    "content_word_new_ratio": "B_semantic_novelty",
    "question_keyword_coverage": "B_semantic_novelty",
    # C. Redundancy and saturation
    "sentence_overlap_consecutive": "C_redundancy",
    "previously_seen_sentence_ratio": "C_redundancy",
    "title_overlap_consecutive": "C_redundancy",
    "previously_seen_title_ratio": "C_redundancy",
    "repeated_content_word_ratio": "C_redundancy",
    "lexical_redundant_sentence_ratio": "C_redundancy",
    "consecutive_low_novelty_steps": "C_redundancy",
    "novelty_trend": "C_redundancy",
    "rolling_mean_tfidf_novelty": "C_redundancy",
    # D. BM25 score dynamics
    "bm25_max": "D_bm25",
    "bm25_mean": "D_bm25",
    "bm25_spread": "D_bm25",
    "bm25_top_margin": "D_bm25",
    "bm25_within_step_cv": "D_bm25",
    "bm25_max_delta": "D_bm25",
    "bm25_mean_delta": "D_bm25",
    "bm25_max_ratio_to_first": "D_bm25",
    "bm25_mean_ratio_to_first": "D_bm25",
    "bm25_max_trend": "D_bm25",
    # E. Multi-hop progression
    "entity_bridge_count": "E_multihop",
    "sentence_bridge_count": "E_multihop",
    "cross_document_entity_ratio": "E_multihop",
    "question_entity_component_size": "E_multihop",
    "entity_graph_component_count": "E_multihop",
    "question_entities_in_new_count": "E_multihop",
    "title_diversity": "E_multihop",
    "new_title_entity_link_count": "E_multihop",
    # Existing prototype Stream B, kept for baseline comparison
    "prototype_new_entity_count": "existing_stream_b",
    "prototype_new_entity_ratio": "existing_stream_b",
    "prototype_doc_overlap_ratio": "existing_stream_b",
    "prototype_new_doc_count": "existing_stream_b",
    "prototype_score_margin": "existing_stream_b",
    "prototype_saturation_flag": "existing_stream_b",
}

STREAM_B_FULL_FEATURE_NAMES = list(FEATURE_GROUPS)

GROUP_FEATURES = {
    group: [name for name, assigned in FEATURE_GROUPS.items() if assigned == group]
    for group in (
        "A_entity",
        "B_semantic_novelty",
        "C_redundancy",
        "D_bm25",
        "E_multihop",
        "F_step_volume",
        "existing_stream_b",
    )
}

EXISTING_STREAM_B_FEATURES = GROUP_FEATURES["existing_stream_b"]


def load_feasibility_config(
    config_path: str | Path = "data/expanded/stream_b_feasibility_config.yaml",
) -> dict[str, Any]:
    path = resolve_path(config_path)
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    return cfg


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg["outputs"]["root"])


def assert_development_split(split: str) -> None:
    if split not in {"train", "validation"}:
        raise PermissionError(
            f"Stream B feasibility work may use only train or validation, not {split}."
        )


def assert_not_sealed_path(path: Path) -> None:
    resolved = path.resolve()
    assert_not_sealed(resolved)
    if "sealed" in resolved.parts or "fresh_test" in resolved.parts:
        raise PermissionError(f"Refusing to read sealed or fresh-test path {path}.")


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _cv(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    if mean == 0:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance) / abs(mean)


def _slope(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values))
    denominator = sum((index - x_mean) ** 2 for index in range(n))
    return _safe_div(numerator, denominator)


def _tfidf_matrices(texts: list[str]):
    cleaned = [text if text and text.strip() else " " for text in texts]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b\w\w+\b",
        min_df=1,
    )
    try:
        matrix = vectorizer.fit_transform(cleaned)
    except ValueError:
        return None
    return matrix


def tfidf_novelty_against_previous(
    new_texts: list[str],
    previous_texts: list[str],
) -> tuple[float, float]:
    """Return mean max cosine similarity to previous evidence and novelty."""
    if not new_texts:
        return 0.0, 0.0
    if not previous_texts:
        return 0.0, 1.0
    matrix = _tfidf_matrices(list(previous_texts) + list(new_texts))
    if matrix is None:
        return 0.0, 1.0
    previous = matrix[: len(previous_texts)]
    current = matrix[len(previous_texts) :]
    similarities = cosine_similarity(current, previous)
    max_similarities = similarities.max(axis=1)
    mean_max = float(np.mean(max_similarities))
    return _finite(mean_max), _finite(1.0 - mean_max)


def tfidf_question_similarity(question: str, evidence_texts: list[str]) -> float:
    if not evidence_texts:
        return 0.0
    evidence = " ".join(text for text in evidence_texts if text)
    if not evidence.strip():
        return 0.0
    matrix = _tfidf_matrices([question or " ", evidence])
    if matrix is None:
        return 0.0
    similarity = cosine_similarity(matrix[0], matrix[1])[0, 0]
    return _finite(float(similarity))


class FullStreamBFeatureExtractor:
    """Incremental candidate-feature extractor for offline replay and live use."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        cache: LinguisticCache | None = None,
    ) -> None:
        self.cfg = cfg or load_feasibility_config()
        model_name = self.cfg.get("spacy", {}).get("model", "en_core_web_sm")
        self.cache = cache or LinguisticCache(model_name)
        progress = self.cfg.get("progress", {})
        self.rolling_window = int(progress.get("rolling_window", 3))
        self.low_novelty_threshold = float(progress.get("low_novelty_threshold", 0.20))
        self.prototype_saturation_window = int(progress.get("prototype_saturation_window", 2))
        self.prototype_saturation_threshold = float(
            progress.get("prototype_saturation_threshold", 1.0)
        )
        self.redundancy_threshold = float(
            self.cfg.get("lexical", {}).get("redundancy_jaccard_threshold", 0.80)
        )
        self.reset("")

    def reset(self, question: str) -> None:
        self.question = question or ""
        self.question_ann = self.cache.annotate(self.question)
        self.question_entities = set(self.question_ann["entity_set"])
        self.question_keywords = set(self.question_ann["content_word_set"])
        self.seen_entities: set[str] = set()
        self.seen_content_words: set[str] = set()
        self.seen_sentence_ids: set[str] = set()
        self.seen_titles: set[str] = set()
        self.previous_sentence_ids: set[str] = set()
        self.previous_titles: set[str] = set()
        self.previous_step_entities: set[str] = set()
        self.previous_sentence_word_sets: list[set[str]] = []
        self.previous_texts: list[str] = []
        self.entity_titles: dict[str, set[str]] = {}
        self.graph = _UnionFind()
        self.novelty_history: list[float] = []
        self.entity_gain_history: list[float] = []
        self.bm25_max_history: list[float] = []
        self.bm25_mean_history: list[float] = []
        self.previous_bm25_max: float | None = None
        self.previous_bm25_mean: float | None = None
        self.first_bm25_max: float | None = None
        self.first_bm25_mean: float | None = None
        self.previous_question_similarity: float | None = None
        self.previous_accum_chars = 0.0
        self.previous_query: str | None = None
        self.low_novelty_run = 0
        self.last_step = -1

    def update(
        self,
        *,
        step: int,
        query: str,
        new_texts: list[str],
        new_sentence_ids: list[str] | None = None,
        new_titles: list[str] | None = None,
        bm25_scores: list[float] | None = None,
        accumulated_texts: list[str] | None = None,
        accumulated_sentence_ids: list[str] | None = None,
        accumulated_titles: list[str] | None = None,
        remaining_unseen_sentences: float | None = None,
    ) -> dict[str, float]:
        if step != self.last_step + 1:
            raise ValueError(
                f"Stream B updates must be incremental. Expected step {self.last_step + 1}, got {step}."
            )

        new_texts = [text or "" for text in (new_texts or [])]
        new_sentence_ids = list(new_sentence_ids or [])
        new_titles = list(new_titles or [])
        accumulated_texts = [text or "" for text in (accumulated_texts or new_texts)]
        accumulated_sentence_ids = list(accumulated_sentence_ids or new_sentence_ids)
        accumulated_titles = list(accumulated_titles or new_titles)

        previous_entities = set(self.seen_entities)
        previous_words = set(self.seen_content_words)
        previous_titles = set(self.seen_titles)
        previous_sentence_ids = set(self.seen_sentence_ids)

        current_entities: set[str] = set()
        current_words: set[str] = set()
        current_sentence_word_sets: list[set[str]] = []
        current_sentence_entity_lists: list[list[str]] = []
        sentence_bridge_count = 0
        for index, text in enumerate(new_texts):
            annotation = self.cache.annotate(text)
            sent_entities = set(annotation["entity_set"])
            current_entities |= sent_entities
            current_words |= annotation["content_word_set"]
            current_sentence_word_sets.append(set(annotation["content_word_set"]))
            current_sentence_entity_lists.extend(annotation["sentence_entities"])
            title = new_titles[index] if index < len(new_titles) else ""
            if title:
                for entity in sent_entities:
                    self.entity_titles.setdefault(entity, set()).add(title)
            if previous_entities and (sent_entities & previous_entities) and (sent_entities - previous_entities):
                sentence_bridge_count += 1

        accum_entities: set[str] = set()
        accum_words: set[str] = set()
        for text in accumulated_texts:
            annotation = self.cache.annotate(text)
            accum_entities |= annotation["entity_set"]
            accum_words |= annotation["content_word_set"]

        new_entities = current_entities - previous_entities
        entity_new_count = float(len(new_entities))
        entity_new_ratio = _safe_div(entity_new_count, max(1.0, float(len(current_entities))))
        entity_overlap_consecutive = jaccard(current_entities, self.previous_step_entities)
        entity_repeat_ratio = (
            _safe_div(len(current_entities & previous_entities), len(current_entities))
            if current_entities
            else 0.0
        )

        if self.question_entities:
            question_has_entities = 1.0
            covered_question_entities = self.question_entities & accum_entities
            question_entity_coverage = len(covered_question_entities) / len(self.question_entities)
            unresolved_count = float(len(self.question_entities - accum_entities))
            unresolved_ratio = unresolved_count / len(self.question_entities)
        else:
            question_has_entities = 0.0
            question_entity_coverage = 0.0
            unresolved_count = 0.0
            unresolved_ratio = 0.0

        tfidf_max_sim, tfidf_novelty = tfidf_novelty_against_previous(
            new_texts, self.previous_texts
        )
        question_similarity = tfidf_question_similarity(self.question, accumulated_texts)
        if self.previous_question_similarity is None:
            question_similarity_delta = 0.0
        else:
            question_similarity_delta = question_similarity - self.previous_question_similarity

        novelty_values = []
        redundant = 0
        for word_set in current_sentence_word_sets:
            if not self.previous_sentence_word_sets:
                novelty_values.append(1.0 if word_set or new_texts else 0.0)
                continue
            best = 0.0
            for previous in self.previous_sentence_word_sets:
                best = max(best, jaccard(word_set, previous))
            novelty_values.append(1.0 - best)
            if best >= self.redundancy_threshold:
                redundant += 1
        lexical_novelty = (
            sum(novelty_values) / len(novelty_values) if novelty_values else 0.0
        )
        lexical_redundant_ratio = (
            redundant / len(novelty_values) if novelty_values else 0.0
        )
        content_word_new_count = float(len(current_words - previous_words))
        content_word_new_ratio = _safe_div(
            content_word_new_count, max(1.0, float(len(current_words)))
        )
        repeated_content_word_ratio = (
            _safe_div(len(current_words & previous_words), len(current_words))
            if current_words
            else 0.0
        )
        if self.question_keywords:
            keyword_coverage = len(self.question_keywords & accum_words) / len(
                self.question_keywords
            )
        else:
            keyword_coverage = 0.0

        current_sentence_id_set = set(new_sentence_ids)
        current_title_set = {title for title in new_titles if title}
        n_retrieved = max(len(new_sentence_ids), len(new_texts), 1)
        previously_seen_sentence_ratio = _safe_div(
            len(current_sentence_id_set & previous_sentence_ids), n_retrieved
        )
        sentence_overlap_consecutive = jaccard(
            current_sentence_id_set, self.previous_sentence_ids
        )
        previously_seen_title_ratio = (
            _safe_div(len(current_title_set & previous_titles), len(current_title_set))
            if current_title_set
            else 0.0
        )
        title_overlap_consecutive = jaccard(current_title_set, self.previous_titles)
        if new_sentence_ids:
            n_new_sentences = float(len(current_sentence_id_set - previous_sentence_ids))
        else:
            n_new_sentences = float(len(new_texts))
        n_new_titles = float(len(current_title_set - previous_titles))

        unique_sentence_ids = set(accumulated_sentence_ids) or (
            previous_sentence_ids | current_sentence_id_set
        )
        unique_titles = {title for title in accumulated_titles if title} or (
            previous_titles | current_title_set
        )
        accum_chars = float(sum(len(text) for text in accumulated_texts))
        accum_chars_delta = accum_chars - self.previous_accum_chars
        remaining = (
            float(remaining_unseen_sentences)
            if remaining_unseen_sentences is not None
            else 0.0
        )
        query_changed = (
            0.0
            if self.previous_query is None
            else (0.0 if (query or "") == self.previous_query else 1.0)
        )

        for sent_entities in current_sentence_entity_lists:
            for entity in sent_entities:
                self.graph.add(entity)
            ordered = sorted(set(sent_entities))
            for i, left in enumerate(ordered):
                for right in ordered[i + 1 :]:
                    self.graph.union(left, right)

        entity_bridge_count = float(len(current_entities & previous_entities))
        new_title_entity_link_count = 0.0
        for title in current_title_set - previous_titles:
            title_entities = {
                entity
                for entity, titles in self.entity_titles.items()
                if title in titles
            }
            if title_entities & previous_entities:
                new_title_entity_link_count += 1.0

        if accum_entities:
            cross_document = sum(
                1
                for entity in accum_entities
                if len(self.entity_titles.get(entity, set())) > 1
            )
            cross_document_entity_ratio = cross_document / len(accum_entities)
        else:
            cross_document_entity_ratio = 0.0

        question_component_entities: set[str] = set()
        for entity in self.question_entities:
            question_component_entities |= self.graph.component_members(entity)
        title_diversity = _safe_div(len(unique_titles), max(1.0, float(len(unique_sentence_ids))))

        scores = [_finite(score) for score in (bm25_scores or [])]
        bm25 = bm25_statistics(scores)
        bm25_cv = _cv(scores)
        if self.previous_bm25_max is None:
            bm25_max_delta = 0.0
            bm25_mean_delta = 0.0
        else:
            bm25_max_delta = bm25["bm25_max"] - self.previous_bm25_max
            bm25_mean_delta = bm25["bm25_mean"] - self.previous_bm25_mean
        if self.first_bm25_max is None:
            self.first_bm25_max = bm25["bm25_max"]
            self.first_bm25_mean = bm25["bm25_mean"]
        bm25_max_ratio_to_first = _safe_div(bm25["bm25_max"], self.first_bm25_max or 0.0)
        bm25_mean_ratio_to_first = _safe_div(bm25["bm25_mean"], self.first_bm25_mean or 0.0)
        self.bm25_max_history.append(bm25["bm25_max"])
        bm25_max_trend = _slope(self.bm25_max_history)

        if tfidf_novelty < self.low_novelty_threshold:
            self.low_novelty_run += 1
        else:
            self.low_novelty_run = 0
        if self.novelty_history:
            novelty_trend = tfidf_novelty - self.novelty_history[-1]
        else:
            novelty_trend = 0.0
        self.novelty_history.append(tfidf_novelty)
        self.entity_gain_history.append(entity_new_count)
        rolling_novelty = sum(self.novelty_history[-self.rolling_window :]) / len(
            self.novelty_history[-self.rolling_window :]
        )

        previous_gains = self.entity_gain_history[:-1]
        window = previous_gains[-self.prototype_saturation_window :]
        if window:
            rolling_avg = sum(window) / len(window)
            prototype_saturation = 1.0 if rolling_avg < self.prototype_saturation_threshold else 0.0
        else:
            prototype_saturation = 0.0

        features = {
            "retrieval_step": float(step),
            "n_unique_sentences": float(len(unique_sentence_ids)),
            "n_new_sentences": n_new_sentences,
            "n_unique_titles": float(len(unique_titles)),
            "n_new_titles": n_new_titles,
            "accum_evidence_chars": accum_chars,
            "accum_evidence_chars_delta": accum_chars_delta,
            "remaining_unseen_sentences": remaining,
            "query_changed": query_changed,
            "entity_new_count": entity_new_count,
            "entity_accum_unique_count": float(len(accum_entities)),
            "entity_new_ratio": entity_new_ratio,
            "entity_overlap_consecutive": entity_overlap_consecutive,
            "entity_repeat_ratio": entity_repeat_ratio,
            "question_entity_coverage": question_entity_coverage,
            "question_has_entities": question_has_entities,
            "unresolved_question_entity_count": unresolved_count,
            "unresolved_question_entity_ratio": unresolved_ratio,
            "tfidf_novelty_mean": tfidf_novelty,
            "tfidf_max_similarity_to_previous": tfidf_max_sim,
            "tfidf_question_evidence_similarity": question_similarity,
            "tfidf_question_evidence_delta": question_similarity_delta,
            "lexical_jaccard_novelty": lexical_novelty,
            "content_word_new_count": content_word_new_count,
            "content_word_new_ratio": content_word_new_ratio,
            "question_keyword_coverage": keyword_coverage,
            "sentence_overlap_consecutive": sentence_overlap_consecutive,
            "previously_seen_sentence_ratio": previously_seen_sentence_ratio,
            "title_overlap_consecutive": title_overlap_consecutive,
            "previously_seen_title_ratio": previously_seen_title_ratio,
            "repeated_content_word_ratio": repeated_content_word_ratio,
            "lexical_redundant_sentence_ratio": lexical_redundant_ratio,
            "consecutive_low_novelty_steps": float(self.low_novelty_run),
            "novelty_trend": novelty_trend,
            "rolling_mean_tfidf_novelty": rolling_novelty,
            "bm25_max": bm25["bm25_max"],
            "bm25_mean": bm25["bm25_mean"],
            "bm25_spread": bm25["bm25_spread"],
            "bm25_top_margin": bm25["bm25_top_margin"],
            "bm25_within_step_cv": bm25_cv,
            "bm25_max_delta": bm25_max_delta,
            "bm25_mean_delta": bm25_mean_delta,
            "bm25_max_ratio_to_first": bm25_max_ratio_to_first,
            "bm25_mean_ratio_to_first": bm25_mean_ratio_to_first,
            "bm25_max_trend": bm25_max_trend,
            "entity_bridge_count": entity_bridge_count,
            "sentence_bridge_count": float(sentence_bridge_count),
            "cross_document_entity_ratio": cross_document_entity_ratio,
            "question_entity_component_size": float(len(question_component_entities)),
            "entity_graph_component_count": float(self.graph.component_count()),
            "question_entities_in_new_count": float(
                len(self.question_entities & current_entities)
            ),
            "title_diversity": title_diversity,
            "new_title_entity_link_count": new_title_entity_link_count,
            "prototype_new_entity_count": entity_new_count,
            "prototype_new_entity_ratio": entity_new_ratio,
            "prototype_doc_overlap_ratio": previously_seen_sentence_ratio,
            "prototype_new_doc_count": n_new_sentences,
            "prototype_score_margin": bm25["bm25_top_margin"],
            "prototype_saturation_flag": prototype_saturation,
        }
        ordered = {name: _finite(features[name]) for name in STREAM_B_FULL_FEATURE_NAMES}

        self.seen_entities |= current_entities
        self.seen_content_words |= current_words
        self.seen_sentence_ids |= current_sentence_id_set
        self.seen_titles |= current_title_set
        self.previous_sentence_ids = set(current_sentence_id_set)
        self.previous_titles = set(current_title_set)
        self.previous_step_entities = set(current_entities)
        self.previous_sentence_word_sets.extend(current_sentence_word_sets)
        self.previous_texts.extend(new_texts)
        self.previous_bm25_max = bm25["bm25_max"]
        self.previous_bm25_mean = bm25["bm25_mean"]
        self.previous_question_similarity = question_similarity
        self.previous_accum_chars = accum_chars
        self.previous_query = query or ""
        self.last_step = step
        return ordered

    def extract_runtime_steps(self, runtime: dict[str, Any]) -> list[dict[str, float]]:
        forbidden = find_forbidden_keys(runtime)
        if forbidden:
            raise ValueError(f"Runtime payload contains forbidden keys: {forbidden}")
        self.reset(runtime.get("question") or "")
        rows = []
        for step in runtime.get("steps") or []:
            accumulated_sentences = step.get("accumulated_sentences") or []
            accumulated_texts = [item.get("text") or "" for item in accumulated_sentences]
            if not accumulated_texts and step.get("accumulated_evidence"):
                accumulated_texts = [step["accumulated_evidence"]]
            accumulated_ids = list(step.get("accumulated_sentence_ids") or [])
            accumulated_titles = list(step.get("accumulated_document_titles") or [])
            if not accumulated_titles and accumulated_sentences:
                accumulated_titles = [item.get("title") or "" for item in accumulated_sentences]
            features = self.update(
                step=int(step["step"]),
                query=step.get("query") or "",
                new_texts=list(step.get("retrieved_document_texts") or []),
                new_sentence_ids=list(step.get("retrieved_sentence_ids") or []),
                new_titles=list(step.get("retrieved_document_titles") or []),
                bm25_scores=original_bm25_scores(step),
                accumulated_texts=accumulated_texts,
                accumulated_sentence_ids=accumulated_ids,
                accumulated_titles=accumulated_titles,
                remaining_unseen_sentences=step.get("remaining_sentences_after_step"),
            )
            rows.append(features)
        return rows


def runtime_view(trajectory: dict[str, Any]) -> dict[str, Any]:
    runtime = trajectory["runtime"]
    return {
        "question": runtime["question"],
        "steps": [
            {field: step.get(field) for field in FULL_RUNTIME_STEP_FIELDS}
            for step in runtime["steps"]
        ],
    }


def extract_trajectory_features(
    trajectory: dict[str, Any],
    extractor: FullStreamBFeatureExtractor | None = None,
) -> list[dict[str, float]]:
    worker = extractor or FullStreamBFeatureExtractor()
    return worker.extract_runtime_steps(runtime_view(trajectory))
