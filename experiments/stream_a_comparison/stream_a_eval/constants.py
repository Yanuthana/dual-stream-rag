"""Pre-specified settings for the Stream A comparison.

These values are fixed before test-set evaluation. They are not tuned on
test labels.
"""

from __future__ import annotations

# Same prefix length as SemanticVerifier.max_evidence_chars. Every model sees
# this prefix, so truncation is shared rather than model-specific.
EVIDENCE_CHAR_LIMIT = 2048

# Non-oracle NLI scores at most this many evidence-derived answer candidates.
MAX_CANDIDATES = 4

# Validation threshold search rejects cutoffs whose false-sufficient rate
# exceeds this cap, unless every cutoff exceeds it.
FALSE_SUFFICIENT_RATE_CAP = 0.25

THRESHOLD_GRID = [i / 20 for i in range(1, 20)]

SEED = 42
N_BOOTSTRAP = 1000

# Normalized MiniLM cosine at or above this value counts as "high similarity"
# in the error analysis. This is not the decision threshold.
HIGH_SIMILARITY_SCORE = 0.70

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEBERTA_MODEL = "cross-encoder/nli-deberta-v3-small"
QWEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SMOKE_N_QUESTIONS = 10
SMOKE_N_VAL = 4
