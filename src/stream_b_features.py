"""Stream B retrieval-trajectory feature extraction.

This module analyses how retrieval progresses. It does not predict evidence
sufficiency and it does not train a stopping controller.

The same extractor is used for offline trajectory replay and later live
retrieval. Features at step t use only the question, the current query,
evidence and original BM25 scores available at step t, and earlier runtime
observations.

Historical prototype Stream B remains in src/trajectory_features.py.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from src.development_trajectories import assert_not_sealed, resolve_path, sha256_file

ROOT = Path(__file__).resolve().parents[1]

STREAM_B_FEATURE_NAMES = [
    "entity_accum_unique_count",
    "entity_new_count",
    "entity_new_ratio",
    "question_entity_coverage",
    "question_has_entities",
    "entity_overlap_new_vs_previous",
    "entity_repeat_consecutive_ratio",
    "lexical_novelty_mean",
    "lexical_max_similarity_to_previous",
    "lexical_redundant_sentence_ratio",
    "content_word_new_count",
    "entity_graph_component_count",
    "question_entity_component_size",
    "entity_new_bridge_count",
    "bm25_mean",
    "bm25_max",
    "bm25_spread",
    "bm25_top_margin",
    "bm25_mean_delta",
    "entity_new_count_delta",
    "lexical_novelty_delta",
    "consecutive_low_novelty_steps",
    "consecutive_low_entity_gain_steps",
    "rolling_mean_entity_new_count",
    "rolling_mean_lexical_novelty",
    "question_keyword_coverage",
    "question_noun_chunk_coverage",
    "question_relation_term_coverage",
]

STEP_INDEX_FEATURE_NAMES = ["retrieval_step"]

FEATURE_GROUPS = {
    "entity_accum_unique_count": "A_entity_coverage",
    "entity_new_count": "A_entity_coverage",
    "entity_new_ratio": "A_entity_coverage",
    "question_entity_coverage": "A_entity_coverage",
    "question_has_entities": "A_entity_coverage",
    "entity_overlap_new_vs_previous": "A_entity_coverage",
    "entity_repeat_consecutive_ratio": "A_entity_coverage",
    "lexical_novelty_mean": "B_lexical_novelty",
    "lexical_max_similarity_to_previous": "B_lexical_novelty",
    "lexical_redundant_sentence_ratio": "B_lexical_novelty",
    "content_word_new_count": "B_lexical_novelty",
    "entity_graph_component_count": "C_entity_connectivity",
    "question_entity_component_size": "C_entity_connectivity",
    "entity_new_bridge_count": "C_entity_connectivity",
    "bm25_mean": "D_retrieval_relevance",
    "bm25_max": "D_retrieval_relevance",
    "bm25_spread": "D_retrieval_relevance",
    "bm25_top_margin": "D_retrieval_relevance",
    "bm25_mean_delta": "D_retrieval_relevance",
    "entity_new_count_delta": "E_progress",
    "lexical_novelty_delta": "E_progress",
    "consecutive_low_novelty_steps": "E_progress",
    "consecutive_low_entity_gain_steps": "E_progress",
    "rolling_mean_entity_new_count": "E_progress",
    "rolling_mean_lexical_novelty": "E_progress",
    "question_keyword_coverage": "F_question_coverage",
    "question_noun_chunk_coverage": "F_question_coverage",
    "question_relation_term_coverage": "F_question_coverage",
    "retrieval_step": "step_index",
}

FORBIDDEN_RUNTIME_KEYS = {
    "answer",
    "gold_answer",
    "supporting_facts",
    "required_supporting_facts",
    "label",
    "labels",
    "supervision",
    "evidence_sufficient",
    "coverage_fraction",
    "coverage_ratio",
    "first_sufficient_step",
    "final_coverage_ratio",
    "sufficient_evidence_reached",
    "condition",
    "retrieval_condition",
    "ranking_noise",
    "ranking_scores",
    "ranking_perturbed",
    "ranking_mechanism",
    "ranking_mechanism_id",
    "question_type",
    "question_level",
    "split",
    "question_id",
}

RUNTIME_STEP_FIELDS = (
    "step",
    "query",
    "retrieved_document_texts",
    "retrieved_sentence_ids",
    "newly_added_sentence_ids",
    "accumulated_sentences",
    "accumulated_evidence",
    "bm25_scores",
    "original_bm25_scores",
)

_WHITESPACE = re.compile(r"\s+")
_NLP = None
_NLP_MODEL = None
_NLP_VERSION = None


def load_feature_config(
    config_path: str | Path = "data/expanded/stream_b_feature_config.yaml",
) -> dict[str, Any]:
    path = resolve_path(config_path)
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    return cfg


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg["outputs"]["root"])


def assert_training_only(split: str) -> None:
    if split != "train":
        raise PermissionError(
            f"Stream B feature development may use only the training split, not {split}."
        )


def assert_not_validation_or_sealed(path: Path) -> None:
    resolved = path.resolve()
    assert_not_sealed(resolved)
    parts = set(resolved.parts)
    if "validation" in parts:
        raise PermissionError(
            f"Refusing to read validation path {path} during Stream B feature development."
        )
    if "sealed" in parts or "fresh_test" in parts:
        raise PermissionError(f"Refusing to read sealed or fresh-test path {path}.")


def get_nlp(model_name: str = "en_core_web_sm"):
    """Load the shared spaCy pipeline once and record its version."""
    global _NLP, _NLP_MODEL, _NLP_VERSION
    if _NLP is None or _NLP_MODEL != model_name:
        import spacy

        _NLP = spacy.load(model_name)
        _NLP_MODEL = model_name
        _NLP_VERSION = str(_NLP.meta.get("version", "unknown"))
    return _NLP


def spacy_model_version(model_name: str = "en_core_web_sm") -> str:
    get_nlp(model_name)
    return str(_NLP_VERSION)


def normalize_entity(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip().lower())


def _finite(value: float) -> float:
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return number


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def original_bm25_scores(step: dict[str, Any]) -> list[float]:
    """Return original BM25 scores. Never read perturbed ranking scores."""
    if "ranking_scores" in step and step.get("original_bm25_scores") is None and step.get("bm25_scores") is None:
        return []
    values = step.get("original_bm25_scores")
    if not values:
        values = step.get("bm25_scores")
    if not values:
        return []
    scores = []
    for item in values:
        if item is None:
            continue
        scores.append(_finite(item))
    return scores


def runtime_prefix(trajectory: dict[str, Any], step_index: int) -> dict[str, Any]:
    """Return a gold-free runtime prefix ending at step_index."""
    runtime = trajectory["runtime"]
    steps = []
    for step in runtime["steps"][: step_index + 1]:
        steps.append({field: step.get(field) for field in RUNTIME_STEP_FIELDS})
    return {
        "question": runtime["question"],
        "steps": steps,
    }


def find_forbidden_keys(payload: Any) -> list[str]:
    found: list[str] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else key
                if key in FORBIDDEN_RUNTIME_KEYS:
                    found.append(child_path)
                walk(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")

    walk(payload, "")
    return found


class LinguisticCache:
    """Annotate each unique text once with spaCy and reuse the result."""

    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self.model_name = model_name
        self._docs: dict[str, dict[str, Any]] = {}
        self.n_spacy_calls = 0

    def annotate(self, text: str) -> dict[str, Any]:
        key = text if text is not None else ""
        cached = self._docs.get(key)
        if cached is not None:
            return cached
        nlp = get_nlp(self.model_name)
        doc = nlp(key)
        self.n_spacy_calls += 1
        entities = []
        seen_entities: set[str] = set()
        for ent in doc.ents:
            normalised = normalize_entity(ent.text)
            if normalised and normalised not in seen_entities:
                seen_entities.add(normalised)
                entities.append(normalised)
        content_words = []
        seen_words: set[str] = set()
        verbs = []
        seen_verbs: set[str] = set()
        for token in doc:
            if token.is_space or token.is_punct or token.is_stop:
                continue
            lemma = (token.lemma_ or token.text).strip().lower()
            if token.pos_ == "VERB" and lemma and lemma not in seen_verbs:
                seen_verbs.add(lemma)
                verbs.append(lemma)
            if not token.is_alpha:
                continue
            if len(lemma) < 2:
                continue
            if lemma not in seen_words:
                seen_words.add(lemma)
                content_words.append(lemma)
        noun_chunks = []
        seen_chunks: set[tuple[str, ...]] = set()
        for chunk in doc.noun_chunks:
            lemmas = []
            for token in chunk:
                if token.is_space or token.is_punct or token.is_stop or not token.is_alpha:
                    continue
                lemma = (token.lemma_ or token.text).strip().lower()
                if len(lemma) >= 2:
                    lemmas.append(lemma)
            key_lemmas = tuple(lemmas)
            if key_lemmas and key_lemmas not in seen_chunks:
                seen_chunks.add(key_lemmas)
                noun_chunks.append(list(key_lemmas))
        sentence_entities = []
        for sent in doc.sents:
            sent_ents = []
            sent_seen: set[str] = set()
            for ent in sent.ents:
                normalised = normalize_entity(ent.text)
                if normalised and normalised not in sent_seen:
                    sent_seen.add(normalised)
                    sent_ents.append(normalised)
            sentence_entities.append(sent_ents)
        if not sentence_entities:
            sentence_entities = [entities]
        payload = {
            "entities": entities,
            "entity_set": set(entities),
            "content_words": content_words,
            "content_word_set": set(content_words),
            "verbs": verbs,
            "verb_set": set(verbs),
            "noun_chunks": noun_chunks,
            "sentence_entities": sentence_entities,
        }
        self._docs[key] = payload
        return payload


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if root_left < root_right:
            self.parent[root_right] = root_left
        else:
            self.parent[root_left] = root_right

    def component_count(self) -> int:
        return len({self.find(item) for item in self.parent})

    def component_members(self, item: str) -> set[str]:
        if item not in self.parent:
            return set()
        root = self.find(item)
        return {node for node in self.parent if self.find(node) == root}


def _edges_from_entities(entities: Iterable[str]) -> set[tuple[str, str]]:
    ordered = sorted(set(entities))
    edges: set[tuple[str, str]] = set()
    for i, left in enumerate(ordered):
        for right in ordered[i + 1 :]:
            edges.add((left, right))
    return edges


def bm25_statistics(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {
            "bm25_mean": 0.0,
            "bm25_max": 0.0,
            "bm25_spread": 0.0,
            "bm25_top_margin": 0.0,
        }
    maximum = max(scores)
    minimum = min(scores)
    mean = sum(scores) / len(scores)
    spread = maximum - minimum if len(scores) >= 2 else 0.0
    if len(scores) >= 2:
        ordered = sorted(scores, reverse=True)
        top1 = ordered[0]
        median = ordered[len(ordered) // 2]
        margin = (top1 - median) / top1 if top1 > 0 else 0.0
    else:
        margin = 0.0
    return {
        "bm25_mean": _finite(mean),
        "bm25_max": _finite(maximum),
        "bm25_spread": _finite(spread),
        "bm25_top_margin": _finite(margin),
    }


class StreamBFeatureExtractor:
    """Incremental Stream B extractor for offline replay and live retrieval."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        cache: LinguisticCache | None = None,
    ) -> None:
        self.cfg = cfg or load_feature_config()
        model_name = self.cfg.get("spacy", {}).get("model", "en_core_web_sm")
        self.cache = cache or LinguisticCache(model_name)
        self.rolling_window = int(self.cfg.get("progress", {}).get("rolling_window", 3))
        self.low_novelty_threshold = float(
            self.cfg.get("progress", {}).get("low_novelty_threshold", 0.20)
        )
        self.low_entity_gain_threshold = float(
            self.cfg.get("progress", {}).get("low_entity_gain_threshold", 0.0)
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
        self.question_verbs = set(self.question_ann["verb_set"])
        self.question_chunks = [set(chunk) for chunk in self.question_ann["noun_chunks"]]
        self.seen_entities: set[str] = set()
        self.seen_content_words: set[str] = set()
        self.previous_sentence_word_sets: list[set[str]] = []
        self.previous_step_entities: set[str] = set()
        self.graph = _UnionFind()
        self.edges: set[tuple[str, str]] = set()
        self.entity_gain_history: list[float] = []
        self.novelty_history: list[float] = []
        self.previous_bm25_mean: float | None = None
        self.low_novelty_run = 0
        self.low_entity_run = 0
        self.last_step = -1

    def update(
        self,
        *,
        step: int,
        query: str,
        new_texts: list[str],
        new_sentence_ids: list[str] | None = None,
        bm25_scores: list[float] | None = None,
        accumulated_texts: list[str] | None = None,
    ) -> dict[str, float]:
        del query  # Query text is accepted for live-loop compatibility.
        if step != self.last_step + 1:
            raise ValueError(
                f"Stream B updates must be incremental. Expected step {self.last_step + 1}, got {step}."
            )

        new_texts = [text or "" for text in (new_texts or [])]
        accumulated_texts = [text or "" for text in (accumulated_texts or [])]
        if not accumulated_texts:
            accumulated_texts = list(new_texts)

        previous_entities = set(self.seen_entities)
        previous_words = set(self.seen_content_words)
        previous_edges = set(self.edges)
        previous_graph_roots = {
            entity: self.graph.find(entity) for entity in self.graph.parent
        }

        current_entities: set[str] = set()
        current_words: set[str] = set()
        current_sentence_word_sets: list[set[str]] = []
        current_sentence_entity_lists: list[list[str]] = []
        for text in new_texts:
            annotation = self.cache.annotate(text)
            current_entities |= annotation["entity_set"]
            current_words |= annotation["content_word_set"]
            current_sentence_word_sets.append(set(annotation["content_word_set"]))
            current_sentence_entity_lists.extend(annotation["sentence_entities"])

        accum_entities: set[str] = set()
        accum_words: set[str] = set()
        for text in accumulated_texts:
            annotation = self.cache.annotate(text)
            accum_entities |= annotation["entity_set"]
            accum_words |= annotation["content_word_set"]

        new_entities = current_entities - previous_entities
        entity_new_count = float(len(new_entities))
        entity_new_ratio = entity_new_count / max(1.0, float(len(current_entities)))
        if current_entities:
            overlap_prev = len(current_entities & previous_entities) / len(current_entities)
            repeat_consecutive = len(current_entities & self.previous_step_entities) / len(
                current_entities
            )
        else:
            overlap_prev = 0.0
            repeat_consecutive = 0.0

        if self.question_entities:
            question_has_entities = 1.0
            question_entity_coverage = len(self.question_entities & accum_entities) / len(
                self.question_entities
            )
        else:
            question_has_entities = 0.0
            question_entity_coverage = 0.0

        novelty_values = []
        max_similarities = []
        redundant = 0
        for word_set in current_sentence_word_sets:
            if not self.previous_sentence_word_sets:
                novelty_values.append(1.0 if word_set or new_texts else 0.0)
                max_similarities.append(0.0)
                continue
            best = 0.0
            for previous in self.previous_sentence_word_sets:
                best = max(best, jaccard(word_set, previous))
            max_similarities.append(best)
            novelty_values.append(1.0 - best)
            if best >= self.redundancy_threshold:
                redundant += 1
        if novelty_values:
            lexical_novelty_mean = sum(novelty_values) / len(novelty_values)
            lexical_max_similarity = max(max_similarities) if max_similarities else 0.0
            lexical_redundant_ratio = redundant / len(novelty_values)
        else:
            lexical_novelty_mean = 0.0
            lexical_max_similarity = 0.0
            lexical_redundant_ratio = 0.0

        content_word_new_count = float(len(current_words - previous_words))

        new_edges: set[tuple[str, str]] = set()
        for sent_entities in current_sentence_entity_lists:
            sentence_edges = _edges_from_entities(sent_entities)
            new_edges |= sentence_edges - previous_edges
            for entity in sent_entities:
                self.graph.add(entity)
            ordered = sorted(set(sent_entities))
            for i, left in enumerate(ordered):
                for right in ordered[i + 1 :]:
                    self.graph.union(left, right)
                    self.edges.add((left, right) if left < right else (right, left))

        bridge_count = 0
        for left, right in new_edges:
            left_root = previous_graph_roots.get(left)
            right_root = previous_graph_roots.get(right)
            if left_root is None or right_root is None or left_root != right_root:
                bridge_count += 1

        component_count = float(self.graph.component_count())
        question_component_entities: set[str] = set()
        for entity in self.question_entities:
            question_component_entities |= self.graph.component_members(entity)
        question_component_size = float(len(question_component_entities))

        scores = [_finite(score) for score in (bm25_scores or [])]
        bm25 = bm25_statistics(scores)
        if self.previous_bm25_mean is None:
            bm25_mean_delta = 0.0
        else:
            bm25_mean_delta = bm25["bm25_mean"] - self.previous_bm25_mean

        if self.entity_gain_history:
            entity_new_count_delta = entity_new_count - self.entity_gain_history[-1]
            lexical_novelty_delta = lexical_novelty_mean - self.novelty_history[-1]
        else:
            entity_new_count_delta = 0.0
            lexical_novelty_delta = 0.0

        if lexical_novelty_mean < self.low_novelty_threshold:
            self.low_novelty_run += 1
        else:
            self.low_novelty_run = 0
        if entity_new_count <= self.low_entity_gain_threshold:
            self.low_entity_run += 1
        else:
            self.low_entity_run = 0

        self.entity_gain_history.append(entity_new_count)
        self.novelty_history.append(lexical_novelty_mean)
        window = self.rolling_window
        rolling_entity = sum(self.entity_gain_history[-window:]) / len(
            self.entity_gain_history[-window:]
        )
        rolling_novelty = sum(self.novelty_history[-window:]) / len(
            self.novelty_history[-window:]
        )

        if self.question_keywords:
            keyword_coverage = len(self.question_keywords & accum_words) / len(
                self.question_keywords
            )
        else:
            keyword_coverage = 0.0
        if self.question_chunks:
            covered_chunks = sum(
                1 for chunk in self.question_chunks if chunk and chunk <= accum_words
            )
            noun_chunk_coverage = covered_chunks / len(self.question_chunks)
        else:
            noun_chunk_coverage = 0.0
        if self.question_verbs:
            relation_coverage = len(self.question_verbs & accum_words) / len(
                self.question_verbs
            )
        else:
            relation_coverage = 0.0

        features = {
            "entity_accum_unique_count": float(len(accum_entities)),
            "entity_new_count": entity_new_count,
            "entity_new_ratio": entity_new_ratio,
            "question_entity_coverage": question_entity_coverage,
            "question_has_entities": question_has_entities,
            "entity_overlap_new_vs_previous": overlap_prev,
            "entity_repeat_consecutive_ratio": repeat_consecutive,
            "lexical_novelty_mean": lexical_novelty_mean,
            "lexical_max_similarity_to_previous": lexical_max_similarity,
            "lexical_redundant_sentence_ratio": lexical_redundant_ratio,
            "content_word_new_count": content_word_new_count,
            "entity_graph_component_count": component_count,
            "question_entity_component_size": question_component_size,
            "entity_new_bridge_count": float(bridge_count),
            "bm25_mean": bm25["bm25_mean"],
            "bm25_max": bm25["bm25_max"],
            "bm25_spread": bm25["bm25_spread"],
            "bm25_top_margin": bm25["bm25_top_margin"],
            "bm25_mean_delta": bm25_mean_delta,
            "entity_new_count_delta": entity_new_count_delta,
            "lexical_novelty_delta": lexical_novelty_delta,
            "consecutive_low_novelty_steps": float(self.low_novelty_run),
            "consecutive_low_entity_gain_steps": float(self.low_entity_run),
            "rolling_mean_entity_new_count": rolling_entity,
            "rolling_mean_lexical_novelty": rolling_novelty,
            "question_keyword_coverage": keyword_coverage,
            "question_noun_chunk_coverage": noun_chunk_coverage,
            "question_relation_term_coverage": relation_coverage,
        }
        ordered = {name: _finite(features[name]) for name in STREAM_B_FEATURE_NAMES}

        self.seen_entities |= current_entities
        self.seen_content_words |= current_words
        self.previous_sentence_word_sets.extend(current_sentence_word_sets)
        self.previous_step_entities = set(current_entities)
        self.previous_bm25_mean = bm25["bm25_mean"]
        self.last_step = step
        return ordered

    def extract_runtime_steps(self, runtime: dict[str, Any]) -> list[dict[str, float]]:
        forbidden = find_forbidden_keys(runtime)
        if forbidden:
            raise ValueError(f"Runtime payload contains forbidden keys: {forbidden}")
        self.reset(runtime.get("question") or "")
        rows = []
        for step in runtime.get("steps") or []:
            new_texts = list(step.get("retrieved_document_texts") or [])
            accumulated = [
                item.get("text") or ""
                for item in (step.get("accumulated_sentences") or [])
            ]
            if not accumulated and step.get("accumulated_evidence"):
                accumulated = [step["accumulated_evidence"]]
            features = self.update(
                step=int(step["step"]),
                query=step.get("query") or "",
                new_texts=new_texts,
                new_sentence_ids=list(step.get("newly_added_sentence_ids") or []),
                bm25_scores=original_bm25_scores(step),
                accumulated_texts=accumulated,
            )
            rows.append(features)
        return rows


def feature_vector(features: dict[str, float], names: list[str] | None = None) -> list[float]:
    ordered_names = names or STREAM_B_FEATURE_NAMES
    return [_finite(features[name]) for name in ordered_names]


def extract_trajectory_features(
    trajectory: dict[str, Any],
    extractor: StreamBFeatureExtractor | None = None,
) -> list[dict[str, Any]]:
    """Extract Stream B features from a stored trajectory using runtime prefixes."""
    worker = extractor or StreamBFeatureExtractor()
    runtime = trajectory["runtime"]
    prefix_runtime = {
        "question": runtime["question"],
        "steps": [
            {field: step.get(field) for field in RUNTIME_STEP_FIELDS}
            for step in runtime["steps"]
        ],
    }
    feature_rows = worker.extract_runtime_steps(prefix_runtime)
    records = []
    for step, features in zip(runtime["steps"], feature_rows):
        records.append(
            {
                "step": int(step["step"]),
                "stream_b": features,
                "step_index": {"retrieval_step": float(step["step"])},
            }
        )
    return records
