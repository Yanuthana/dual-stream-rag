"""retriever.py — BM25 retrieval over per-question HotpotQA context passages.

DESIGN NOTES
------------
Each HotpotQA question comes with ~10 context passages (gold + distractors).
We build a separate BM25 index for every question over its own passages.
This is a *closed-corpus* setting: the retriever never touches open Wikipedia.

FOLLOW-UP QUERY STRATEGY (documented limitation)
-------------------------------------------------
Repeating the same BM25 query returns identical results every time, so
subsequent search loops need a different query.  Two strategies are supported:

  entity_augmented (default):
    Loop 0 uses the original question.
    Loop k (k ≥ 1) appends new named entities found in loop k-1 results to
    the original question.  Entities already seen in any previous loop are
    excluded.  If spaCy is unavailable the strategy falls back to "offset".
    This is a *simplified heuristic*, not a full query-reformulation agent.
    A real system would use partial answers to compose targeted sub-questions.

  offset:
    At loop k, retrieve the next top-K unseen passages by excluding already-
    retrieved document IDs from consideration.  Simple and deterministic but
    ignores semantic content of retrieved text.

Document IDs
------------
Documents are identified by (title, sentence_index) string keys of the form
"TITLE|||SENT_IDX".  This allows exact overlap tracking across loops without
relying on text similarity.
"""

from __future__ import annotations

import re
import string
from typing import Any

# rank-bm25 must be installed.  We import lazily so the module can be imported
# for type-checking even before the package is installed.
try:
    from rank_bm25 import BM25Okapi
    _BM25_AVAILABLE = True
except ImportError:
    _BM25_AVAILABLE = False
    BM25Okapi = None  # type: ignore

# spaCy is optional — used for entity-augmented follow-up queries.
try:
    import spacy
    _SPACY_AVAILABLE = True
except ImportError:
    _SPACY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Module-level spaCy nlp object (loaded once on first use)
# ---------------------------------------------------------------------------
_nlp = None


def _get_nlp(model_name: str = "en_core_web_sm"):
    """Return a cached spaCy nlp pipeline."""
    global _nlp
    if _nlp is None:
        if not _SPACY_AVAILABLE:
            return None
        try:
            _nlp = spacy.load(model_name, disable=["parser", "tagger", "lemmatizer"])
        except OSError:
            print(
                f"WARNING: spaCy model '{model_name}' not found.  "
                "Run: python -m spacy download en_core_web_sm\n"
                "Falling back to 'offset' follow-up query strategy."
            )
            _nlp = None
    return _nlp


# ---------------------------------------------------------------------------
# Document ID helpers
# ---------------------------------------------------------------------------
SEP = "|||"


def make_doc_id(title: str, sent_idx: int) -> str:
    return f"{title}{SEP}{sent_idx}"


def parse_doc_id(doc_id: str) -> tuple[str, int]:
    parts = doc_id.split(SEP, maxsplit=1)
    return parts[0], int(parts[1])


# ---------------------------------------------------------------------------
# Text tokenisation for BM25
# ---------------------------------------------------------------------------
_PUNCT_RE = re.compile(r"[" + re.escape(string.punctuation) + r"]")
_STOP_WORDS = {
    "a", "an", "the", "is", "in", "of", "and", "to", "was", "are",
    "for", "on", "with", "at", "by", "this", "that", "it", "be",
    "as", "from", "or", "which", "have", "has", "had",
}


def tokenise(text: str) -> list[str]:
    """Lowercase, remove punctuation, split on whitespace, drop stop words."""
    text = _PUNCT_RE.sub(" ", text.lower())
    return [t for t in text.split() if t and t not in _STOP_WORDS]


# ---------------------------------------------------------------------------
# BM25Index: wraps one question's passage corpus
# ---------------------------------------------------------------------------
class BM25Index:
    """BM25 index built from a single HotpotQA question's context passages.

    Args:
        record: A HotpotQA record with a "context" field.
        spacy_model: spaCy model name for NER (entity_augmented strategy).
    """

    def __init__(
        self,
        record: dict[str, Any],
        spacy_model: str = "en_core_web_sm",
    ) -> None:
        if not _BM25_AVAILABLE:
            raise ImportError(
                "rank-bm25 is not installed.  Run: pip install rank-bm25"
            )

        self._record = record
        self._spacy_model = spacy_model

        # Build corpus: one entry per sentence across all passages.
        self._doc_ids: list[str] = []
        self._doc_texts: list[str] = []

        for title, sentences in record["context"]:
            for sent_idx, sent_text in enumerate(sentences):
                self._doc_ids.append(make_doc_id(title, sent_idx))
                self._doc_texts.append(sent_text)

        tokenised_corpus = [tokenise(t) for t in self._doc_texts]
        self._bm25 = BM25Okapi(tokenised_corpus)

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run BM25 retrieval and return top-K results.

        Args:
            query: Query string.
            top_k: Number of results to return.
            exclude_ids: Document IDs to exclude (already retrieved).

        Returns:
            List of dicts with keys: doc_id, title, sent_idx, text, score.
            Sorted by score descending.  Length may be < top_k if the corpus
            is small after exclusions.
        """
        tokens = tokenise(query)
        if not tokens:
            tokens = ["unknown"]

        scores = self._bm25.get_scores(tokens)

        # Collect (score, index) pairs, excluding already-seen docs.
        exclude = exclude_ids or set()
        candidates = [
            (scores[i], i)
            for i in range(len(self._doc_ids))
            if self._doc_ids[i] not in exclude
        ]
        candidates.sort(key=lambda x: x[0], reverse=True)
        candidates = candidates[:top_k]

        results = []
        for score, idx in candidates:
            title, sent_idx = parse_doc_id(self._doc_ids[idx])
            results.append(
                {
                    "doc_id": self._doc_ids[idx],
                    "title": title,
                    "sent_idx": sent_idx,
                    "text": self._doc_texts[idx],
                    "score": float(score),
                }
            )
        return results

    # ------------------------------------------------------------------
    # Follow-up query generation
    # ------------------------------------------------------------------
    def entity_augmented_query(
        self,
        original_question: str,
        previous_texts: list[str],
        seen_entities: set[str],
    ) -> tuple[str, set[str]]:
        """Build a follow-up query by appending new named entities.

        Args:
            original_question: The user's original question.
            previous_texts: Sentences retrieved in the most recent loop.
            seen_entities: Entities already seen in previous loops.

        Returns:
            (query_string, updated_seen_entities)
        """
        nlp = _get_nlp(self._spacy_model)
        if nlp is None:
            # Fallback: return original question unchanged.
            return original_question, seen_entities

        new_entities: list[str] = []
        for text in previous_texts:
            doc = nlp(text)
            for ent in doc.ents:
                ent_text = ent.text.strip()
                if ent_text and ent_text.lower() not in seen_entities:
                    new_entities.append(ent_text)
                    seen_entities = seen_entities | {ent_text.lower()}

        if new_entities:
            query = original_question + " " + " ".join(new_entities[:5])
        else:
            query = original_question

        return query, seen_entities


# ---------------------------------------------------------------------------
# RetrievalSession: manages a full multi-loop retrieval for one question
# ---------------------------------------------------------------------------
class RetrievalSession:
    """Run multi-loop BM25 retrieval for a single question.

    Args:
        record: HotpotQA record.
        top_k: Documents returned per loop.
        max_loops: Maximum number of retrieval loops.
        strategy: "entity_augmented" | "offset".
        spacy_model: spaCy model name.
        extra_passages: Additional (title, sentences) pairs injected into the
                        corpus for robustness experiments (Conditions B/C).
    """

    def __init__(
        self,
        record: dict[str, Any],
        top_k: int = 3,
        max_loops: int = 6,
        strategy: str = "entity_augmented",
        spacy_model: str = "en_core_web_sm",
        extra_passages: list[tuple[str, list[str]]] | None = None,
    ) -> None:
        # Optionally inject extra passages for robustness testing.
        if extra_passages:
            augmented_record = dict(record)
            augmented_record["context"] = list(record["context"]) + list(extra_passages)
            self._record = augmented_record
        else:
            self._record = record

        self._original_record = record
        self._top_k = top_k
        self._max_loops = max_loops
        self._strategy = strategy
        self._index = BM25Index(self._record, spacy_model=spacy_model)

    def run(self) -> list[dict[str, Any]]:
        """Execute all retrieval loops and return the trajectory.

        Returns:
            List of step dicts (one per loop), each containing:
              step, query, retrieved_doc_ids, retrieved_texts, bm25_scores,
              accumulated_doc_ids, accumulated_evidence
        """
        question = self._record["question"]
        seen_ids: set[str] = set()
        seen_entities: set[str] = set()
        accumulated_texts: list[str] = []
        accumulated_ids: list[str] = []
        trajectory: list[dict[str, Any]] = []

        current_query = question

        for step in range(self._max_loops):
            # Choose exclusion set based on strategy.
            if self._strategy == "offset":
                exclude = seen_ids
            else:
                # entity_augmented: also exclude already-seen IDs to avoid
                # exact repeats; new entities guide the query.
                exclude = seen_ids

            results = self._index.retrieve(
                current_query, top_k=self._top_k, exclude_ids=exclude
            )

            if not results:
                # Corpus exhausted — stop early.
                break

            step_ids = [r["doc_id"] for r in results]
            step_texts = [r["text"] for r in results]
            step_scores = [r["score"] for r in results]

            # Update accumulated evidence.
            for doc_id, text in zip(step_ids, step_texts):
                if doc_id not in seen_ids:
                    accumulated_ids.append(doc_id)
                    accumulated_texts.append(text)
                    seen_ids.add(doc_id)

            trajectory.append(
                {
                    "step": step,
                    "query": current_query,
                    "retrieved_doc_ids": step_ids,
                    "retrieved_texts": step_texts,
                    "bm25_scores": step_scores,
                    "accumulated_doc_ids": list(accumulated_ids),
                    "accumulated_evidence": " ".join(accumulated_texts),
                }
            )

            # Build query for next loop.
            if self._strategy == "entity_augmented":
                current_query, seen_entities = self._index.entity_augmented_query(
                    question, step_texts, seen_entities
                )
            # For "offset" strategy, the query stays the same; exclusion handles novelty.

        return trajectory
