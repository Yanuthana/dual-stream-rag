"""trajectory_features.py — Stream B: Retrieval Trajectory Dynamics.

Extracts four features from the retrieval history at each step.
These features capture *how retrieval is progressing*, not what the evidence says.

FEATURE DEFINITIONS
-------------------
F1  new_entity_count
    Number of named entities in the current step's retrieved text that were
    NOT seen in any previous step.  Uses spaCy NER (en_core_web_sm).
    Fallback: count of new whitespace tokens (if spaCy unavailable).

F1b new_entity_ratio
    new_entity_count / max(1, total_entities_in_current_step)
    Normalised information gain ratio.

F2  doc_overlap_ratio
    Fraction of this step's retrieved doc IDs that appeared in a previous step.
    0.0 = all new; 1.0 = exact repeat of previous results.

F2b new_doc_count
    Number of genuinely new document IDs in this step.

F3  score_margin
    BM25 top-1 score minus the median of top-K scores, divided by the top-1
    score (within-query normalisation).

    LIMITATION: BM25 scores are not comparable across queries or across
    retrieval conditions.  Within-query normalisation mitigates but does not
    eliminate this.  Do not compare F3 values across different questions.

F4  saturation_flag
    1 if the rolling average of new_entity_count over the last
    `window` steps is below `threshold`, else 0.

    IMPORTANT: saturation ≠ evidence sufficiency.  A poor retriever can
    saturate on irrelevant content.  Stream A must independently verify
    sufficiency.  Do not use F4 alone as a stopping criterion.
"""

from __future__ import annotations

from typing import Any

# spaCy is optional.
try:
    import spacy
    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False

_nlp = None


def _get_nlp(model_name: str = "en_core_web_sm"):
    global _nlp
    if _nlp is None and _SPACY_AVAILABLE:
        try:
            _nlp = spacy.load(model_name, disable=["parser", "tagger", "lemmatizer"])
        except OSError:
            _nlp = None
    return _nlp


def _extract_entities(texts: list[str], nlp) -> set[str]:
    """Return lowercase entity strings from a list of sentences."""
    entities: set[str] = set()
    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            e = ent.text.strip().lower()
            if e:
                entities.add(e)
    return entities


def _extract_tokens(texts: list[str]) -> set[str]:
    """Fallback: return unique non-trivial tokens (no spaCy)."""
    tokens: set[str] = set()
    for text in texts:
        for t in text.lower().split():
            if len(t) > 3:
                tokens.add(t)
    return tokens


# ---------------------------------------------------------------------------
# Per-step feature extraction
# ---------------------------------------------------------------------------
def extract_step_features(
    step: int,
    current_texts: list[str],
    current_doc_ids: list[str],
    current_scores: list[float],
    history_doc_ids: set[str],
    history_entities: set[str],
    prev_entity_counts: list[float],
    saturation_window: int = 2,
    saturation_threshold: float = 1.0,
    spacy_model: str = "en_core_web_sm",
) -> dict[str, float]:
    """Compute Stream B features for one retrieval step.

    Args:
        step: 0-based retrieval loop index.
        current_texts: Retrieved passage texts at this step.
        current_doc_ids: Retrieved document IDs at this step.
        current_scores: BM25 scores at this step.
        history_doc_ids: All document IDs seen in *previous* steps.
        history_entities: All entities seen in *previous* steps.
        prev_entity_counts: new_entity_count values from previous steps.
        saturation_window: Rolling window size for saturation.
        saturation_threshold: Rolling average threshold below → saturated.
        spacy_model: spaCy model name.

    Returns:
        Dict of feature name → float value.
    """
    nlp = _get_nlp(spacy_model)

    # --- F1: New entity count ---
    if nlp is not None:
        current_entities = _extract_entities(current_texts, nlp)
        entity_fn = "spacy_ner"
    else:
        current_entities = _extract_tokens(current_texts)
        entity_fn = "token_fallback"

    new_entities = current_entities - history_entities
    new_entity_count = float(len(new_entities))
    total_entities = float(len(current_entities))
    new_entity_ratio = new_entity_count / max(1.0, total_entities)

    # --- F2: Document overlap ---
    n_retrieved = len(current_doc_ids)
    repeated = sum(1 for d in current_doc_ids if d in history_doc_ids)
    doc_overlap_ratio = repeated / max(1, n_retrieved)
    new_doc_count = float(n_retrieved - repeated)

    # --- F3: BM25 score margin ---
    if len(current_scores) >= 2:
        sorted_scores = sorted(current_scores, reverse=True)
        top1 = sorted_scores[0]
        # Median of all scores
        mid = len(sorted_scores) // 2
        median_score = sorted_scores[mid]
        if top1 > 0:
            score_margin = (top1 - median_score) / top1
        else:
            score_margin = 0.0
    elif len(current_scores) == 1:
        score_margin = 0.0
    else:
        score_margin = 0.0

    # --- F4: Saturation flag ---
    counts_window = prev_entity_counts[-saturation_window:]
    if len(counts_window) > 0:
        rolling_avg = sum(counts_window) / len(counts_window)
        # Also include the current step's count for recency
        all_counts = counts_window + [new_entity_count]
        rolling_avg = sum(all_counts) / len(all_counts)
        saturation_flag = 1.0 if rolling_avg <= saturation_threshold else 0.0
    else:
        # First step — never saturated.
        saturation_flag = 0.0

    return {
        "step": float(step),
        "new_entity_count": new_entity_count,
        "new_entity_ratio": new_entity_ratio,
        "doc_overlap_ratio": doc_overlap_ratio,
        "new_doc_count": new_doc_count,
        "score_margin": score_margin,
        "saturation_flag": saturation_flag,
        "entity_extraction_method": entity_fn,
    }


# ---------------------------------------------------------------------------
# Trajectory-level feature extraction
# ---------------------------------------------------------------------------
class TrajectoryFeatureExtractor:
    """Extract Stream B features for all steps of a trajectory.

    Usage:
        extractor = TrajectoryFeatureExtractor()
        features = extractor.extract(trajectory_steps)

    where trajectory_steps is the "steps" list from a trajectory dict.
    """

    def __init__(
        self,
        saturation_window: int = 2,
        saturation_threshold: float = 1.0,
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        self.saturation_window = saturation_window
        self.saturation_threshold = saturation_threshold
        self.spacy_model = spacy_model

    def extract(self, steps: list[dict[str, Any]]) -> list[dict[str, float]]:
        """Extract features for every step in a trajectory.

        Args:
            steps: List of step dicts from trajectory_generator output.
                   Each step must have: step, retrieved_texts, retrieved_doc_ids,
                   bm25_scores, accumulated_doc_ids.

        Returns:
            List of feature dicts, one per step, in the same order.
        """
        history_doc_ids: set[str] = set()
        history_entities: set[str] = set()
        prev_entity_counts: list[float] = []
        results: list[dict[str, float]] = []

        for step_dict in steps:
            step_idx = step_dict["step"]
            current_texts = step_dict["retrieved_texts"]
            current_doc_ids = step_dict["retrieved_doc_ids"]
            current_scores = step_dict["bm25_scores"]

            feats = extract_step_features(
                step=step_idx,
                current_texts=current_texts,
                current_doc_ids=current_doc_ids,
                current_scores=current_scores,
                history_doc_ids=history_doc_ids,
                history_entities=history_entities,
                prev_entity_counts=prev_entity_counts,
                saturation_window=self.saturation_window,
                saturation_threshold=self.saturation_threshold,
                spacy_model=self.spacy_model,
            )
            results.append(feats)

            # Update history for next step.
            # Extract entities for history update (reuse nlp).
            nlp = _get_nlp(self.spacy_model)
            if nlp is not None:
                step_entities = _extract_entities(current_texts, nlp)
            else:
                step_entities = _extract_tokens(current_texts)

            history_entities = history_entities | step_entities
            for d in current_doc_ids:
                history_doc_ids.add(d)
            prev_entity_counts.append(feats["new_entity_count"])

        return results


# ---------------------------------------------------------------------------
# Feature vector helper (for classifier input)
# ---------------------------------------------------------------------------
FEATURE_NAMES = [
    "stream_a_score",
    "new_entity_count",
    "new_entity_ratio",
    "doc_overlap_ratio",
    "new_doc_count",
    "score_margin",
    "saturation_flag",
    "step",
]


def build_feature_vector(
    stream_a_score: float,
    stream_b_features: dict[str, float],
) -> list[float]:
    """Combine Stream A score and Stream B features into a fixed-length vector.

    The order must match FEATURE_NAMES.

    Args:
        stream_a_score: Semantic sufficiency score from Stream A.
        stream_b_features: Dict from extract_step_features().

    Returns:
        List of floats in FEATURE_NAMES order.
    """
    return [
        stream_a_score,
        stream_b_features["new_entity_count"],
        stream_b_features["new_entity_ratio"],
        stream_b_features["doc_overlap_ratio"],
        stream_b_features["new_doc_count"],
        stream_b_features["score_margin"],
        stream_b_features["saturation_flag"],
        stream_b_features["step"],
    ]
