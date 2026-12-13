"""semantic_verifier.py — Stream A: Semantic Evidence Sufficiency Estimator.

IMPORTANT RESEARCH LIMITATIONS (must be documented in all reports)
------------------------------------------------------------------
1. The NLI model treats the question as a natural-language hypothesis and the
   accumulated evidence as the premise.  This is a *heuristic approximation*.
   NLI entailment does not equal evidence sufficiency.

2. The output score is NOT a calibrated probability.  Do not report it as
   "probability that evidence is sufficient."  Report it as "NLI entailment
   score" or "semantic sufficiency approximation."

3. Multi-hop questions require combining information from multiple passages.
   Small NLI models are trained on single-sentence-pair NLI tasks and cannot
   reliably verify multi-hop reasoning chains.

4. The fallback cosine-similarity score is even weaker — it measures topical
   relevance, not logical sufficiency.

PRIMARY MODEL: cross-encoder/nli-deberta-v3-small (loaded via transformers)
  - ~184 MB download.
  - CPU-compatible on M1 Mac.
  - Loaded with AutoModelForSequenceClassification (not sentence-transformers
    CrossEncoder, which requires a sentence-transformers wrapper format).
  - Returns entailment / neutral / contradiction logits.
  - We use the entailment score after softmax normalisation.

FALLBACK MODEL: sentence-transformers/all-MiniLM-L6-v2
  - Already cached at ~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2
  - Returns cosine similarity between evidence embedding and question embedding.
  - Flagged as "cosine_similarity_fallback" in all outputs.

JEV (TypeSafe System One) — used when model_name is a Jev id or alias
  - Package: typesafe-sdk. This is Jev, not Nano-JEV.
  - Docs: https://docs.typesafe.ai/sdk/python
  - One Noul question asks whether the retrieved paragraphs state every fact
    needed to answer the question. The score is that yes-probability.
  - Requires TYPESAFE_API_KEY. A Jev failure is reported and not replaced
    with NLI, cosine similarity, or Nano-JEV.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

# HuggingFace cache configuration.
# Prefer the existing default cache (~/.cache/huggingface) when it is
# readable and contains models.  Fall back to a project-local cache only
# when the default location is not accessible (e.g. sandbox permission issues).
_DEFAULT_HF_CACHE = Path.home() / ".cache" / "huggingface"
_PROJECT_HF_CACHE = Path(__file__).parent.parent / "data" / "hf_cache"

if _DEFAULT_HF_CACHE.exists() and os.access(_DEFAULT_HF_CACHE, os.R_OK):
    # Use existing default cache; do not redirect.
    _HF_CACHE = _DEFAULT_HF_CACHE
else:
    # Redirect to project-local writable location.
    _HF_CACHE = _PROJECT_HF_CACHE
    _HF_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(_HF_CACHE))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(_HF_CACHE))

# Lazy imports — not available until pip install completes.
_transformers_available = False
try:
    import torch
    import numpy as np
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    _transformers_available = True
except ImportError:
    pass

_sentence_transformers_available = False
try:
    from sentence_transformers import SentenceTransformer
    _sentence_transformers_available = True
except ImportError:
    pass

# Official Jev aliases and versioned ids. See https://docs.typesafe.ai/models
_JEV_ALIASES = frozenset({"jev", "jev-latest", "jev-preview"})
_JEV_VERSION_RE = re.compile(r"^jev-\d+\.\d+\.\d+$")

# Sufficiency question from the TypeSafe "Verifying LLM answers" cookbook.
# https://docs.typesafe.ai/cookbooks/verify_llm_outputs
_JEV_SUFFICIENT_INSTRUCTIONS = (
    "Do the paragraphs state every fact needed to answer the question?"
)
_JEV_SUFFICIENT_TRUE = (
    "each step from the question to its answer is stated in the paragraphs"
)
_JEV_SUFFICIENT_FALSE = (
    "at least one step from the question to its answer is not stated in the paragraphs"
)


def is_jev_model(model_name: str) -> bool:
    """Return True for a TypeSafe Jev id or alias, and False for Nano-JEV."""
    name = model_name.strip().lower()
    if "nano" in name:
        return False
    return name in _JEV_ALIASES or _JEV_VERSION_RE.fullmatch(name) is not None


def jev_evidence_sha256(question: str, evidence: str) -> str:
    """Hash the question and retrieved evidence that Jev actually scored."""
    payload = f"{question}\n{evidence}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class SemanticVerifier:
    """Stream A: estimate whether accumulated evidence is sufficient to answer
    a multi-hop question.

    Args:
        model_name: "jev-latest" (or another Jev id) for TypeSafe Jev, a
                    HuggingFace NLI id such as "cross-encoder/nli-deberta-v3-small",
                    or "sentence-transformers/all-MiniLM-L6-v2" for cosine fallback.
        cache_dir: Directory to cache (question_id, step) → score results.
                   Pass None to disable caching.
        max_evidence_chars: Truncate accumulated evidence to this many characters
                            for the local NLI and cosine models. Jev is not
                            truncated here; its context limit is enforced by the API.
    """

    NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
    COSINE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        model_name: str = NLI_MODEL,
        cache_dir: str | Path | None = None,
        max_evidence_chars: int = 2048,
    ) -> None:
        self.model_name = model_name
        self.max_evidence_chars = max_evidence_chars
        self._use_jev = is_jev_model(model_name)
        self._mode: str = "unloaded"
        self._model = None
        self._tokenizer = None
        self._client = None
        self._resolved_model: str | None = None
        self._cache: dict[str, Any] = {}
        self._load_time_s: float = 0.0

        self._cache_dir = Path(cache_dir) if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_disk_cache()

        self._load_model(model_name)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self, model_name: str) -> None:
        t0 = time.time()
        lowered = model_name.lower()
        if "nano-jev" in lowered or "nanojev" in lowered:
            raise ValueError(
                f"Refusing model '{model_name}'. Stream A uses Jev "
                "(typesafe-sdk), not Nano-JEV."
            )
        if is_jev_model(model_name):
            self._load_jev(model_name, t0)
            return

        # Try NLI model via transformers (AutoModel) first.
        if "nli" in model_name.lower() or "cross-encoder" in model_name:
            if _transformers_available:
                try:
                    print(f"Loading NLI model: {model_name} ...")
                    self._tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
                    self._model.eval()
                    self._mode = "transformers_nli"
                    self._load_time_s = time.time() - t0
                    print(
                        f"Stream A loaded: {model_name} in {self._mode} mode "
                        f"({self._load_time_s:.1f}s)"
                    )
                    return
                except Exception as exc:
                    print(
                        f"WARNING: Failed to load NLI model '{model_name}': {exc}\n"
                        f"Falling back to cosine similarity with {self.COSINE_MODEL}."
                    )
            else:
                print("WARNING: transformers not available.  Falling back to cosine model.")

        # Try cosine similarity model via sentence-transformers.
        if _sentence_transformers_available:
            cosine_name = (
                model_name if ("MiniLM" in model_name or "mpnet" in model_name)
                else self.COSINE_MODEL
            )
            # Try loading from local snapshot cache first (avoids hub network call).
            local_snapshot = self._find_local_snapshot(cosine_name)
            load_name = local_snapshot if local_snapshot else cosine_name

            try:
                print(f"Loading cosine model from: {load_name} ...")
                self._model = SentenceTransformer(load_name, local_files_only=bool(local_snapshot))
                self._mode = "cosine_similarity_fallback"
                self.model_name = cosine_name
                self._load_time_s = time.time() - t0
                print(
                    f"Stream A loaded: {cosine_name} in {self._mode} mode "
                    f"({self._load_time_s:.1f}s)\n"
                    "NOTE: Cosine similarity is weaker than NLI entailment. "
                    "Document this in all reports."
                )
                return
            except Exception as exc2:
                print(f"WARNING: Cosine fallback also failed: {exc2}. Using dummy scores.")

        self._mode = "unavailable"
        print("WARNING: No model loaded. Stream A will return 0.5 for all inputs.")

    # ------------------------------------------------------------------
    # Local model snapshot lookup
    # ------------------------------------------------------------------
    @staticmethod
    def _find_local_snapshot(model_name: str) -> str | None:
        """Find a locally cached HuggingFace model snapshot directory.

        Converts a model name like "sentence-transformers/all-MiniLM-L6-v2"
        to a filesystem path under ~/.cache/huggingface/hub/.

        Returns:
            Absolute path to the snapshot directory, or None if not found.
        """
        slug = "models--" + model_name.replace("/", "--")
        candidates = [
            Path.home() / ".cache" / "huggingface" / "hub" / slug,
            _HF_CACHE / "hub" / slug,
        ]
        for base in candidates:
            snapshots_dir = base / "snapshots"
            if snapshots_dir.exists():
                snaps = sorted(snapshots_dir.iterdir())
                if snaps:
                    return str(snaps[-1])  # Latest snapshot.
        return None

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------
    def _cache_key(self, question_id: str, step: int) -> str:
        return f"{question_id}|||{step}"

    def _cache_path(self) -> Path | None:
        """Jev scores stay in their own file so they cannot reuse cosine scores."""
        if self._cache_dir is None:
            return None
        name = "stream_a_jev_cache.json" if self._use_jev else "stream_a_cache.json"
        return self._cache_dir / name

    def _load_disk_cache(self) -> None:
        cache_file = self._cache_path()
        if cache_file is not None and cache_file.exists():
            with cache_file.open() as fh:
                self._cache = json.load(fh)
            print(f"Stream A cache loaded: {len(self._cache)} entries.")

    def save_cache(self) -> None:
        """Persist in-memory cache to disk."""
        cache_file = self._cache_path()
        if cache_file is None:
            return
        with cache_file.open("w") as fh:
            json.dump(self._cache, fh)

    def _load_jev(self, model_name: str, started: float) -> None:
        """Open the TypeSafe client for Jev. Do not fall back to another model."""
        try:
            from typesafe_sdk import TypeSafeClient
        except ImportError as exc:
            print(
                "ERROR: Jev is not installed. Stream A requires typesafe-sdk, "
                "the TypeSafe Python SDK. This is not the nano-jev package.\n"
                "Install with: pip install typesafe-sdk"
            )
            raise RuntimeError("typesafe-sdk is required for Jev Stream A.") from exc

        print(f"Loading Jev ({model_name}) via typesafe-sdk ...")
        try:
            self._client = TypeSafeClient(model=model_name)
        except Exception as exc:
            print(
                f"ERROR: Failed to create the Jev client for '{model_name}': "
                f"{type(exc).__name__}: {exc}\n"
                "Set TYPESAFE_API_KEY to a TypeSafe API key. "
                "Stream A will not fall back to another model."
            )
            raise

        self._mode = "jev"
        self.model_name = model_name
        self._load_time_s = time.time() - started
        print(
            f"Stream A loaded: Jev model '{model_name}' via typesafe-sdk "
            f"({self._load_time_s:.1f}s). Nano-JEV is not used."
        )

    def _jev_score(self, question: str, evidence: str) -> tuple[float, str]:
        """Ask Jev whether the retrieved paragraphs are sufficient.

        The state and Noul follow the official TypeSafe sufficiency question:
        https://docs.typesafe.ai/cookbooks/verify_llm_outputs
        """
        from typesafe_sdk import Noul, NoulCriteria, TypeSafeError

        state = {
            "question": question,
            "paragraphs": evidence,
        }
        noul = Noul(
            instructions=_JEV_SUFFICIENT_INSTRUCTIONS,
            criteria=NoulCriteria(
                true=_JEV_SUFFICIENT_TRUE,
                false=_JEV_SUFFICIENT_FALSE,
            ),
        )
        try:
            response = self._client.system_one(
                state=state,
                questions={"sufficient": noul},
                model=self.model_name,
            )
        except TypeSafeError as exc:
            print(f"ERROR: Jev request failed: {type(exc).__name__}: {exc}")
            raise

        resolved = str(response.model)
        if "nano" in resolved.lower() or not resolved.lower().startswith("jev"):
            raise RuntimeError(
                f"Stream A expected a Jev model id, received '{resolved}'."
            )
        if self._resolved_model != resolved:
            self._resolved_model = resolved
            print(
                f"Stream A Jev response model: {resolved} "
                f"(requested {self.model_name})"
            )
        score = float(response.nouls["sufficient"].noul)
        if not 0.0 <= score <= 1.0:
            raise RuntimeError(f"Jev sufficiency probability out of range: {score}")
        usage = getattr(response, "usage", None)
        return {
            "score": score,
            "model": resolved,
            "input_tokens": getattr(usage, "input_tokens", None) if usage else None,
            "output_tokens": getattr(usage, "output_tokens", None) if usage else None,
        }

    def _validated_jev_record(
        self,
        stored: Any,
        question: str,
        evidence: str,
        question_id: str,
        step: int,
    ) -> dict[str, Any] | None:
        """Accept a cached Jev score only when model, question, and evidence match."""
        if not isinstance(stored, dict):
            return None
        model = str(stored.get("model", ""))
        if "nano" in model.lower() or not model.lower().startswith("jev"):
            return None
        if stored.get("requested_model") != self.model_name:
            return None
        if stored.get("question_id") != question_id or stored.get("step") != step:
            return None
        expected = jev_evidence_sha256(question, evidence)
        if stored.get("evidence_sha256") != expected:
            return None
        return stored

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------
    def score(
        self,
        question: str,
        accumulated_evidence: str,
        question_id: str | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        """Compute a semantic sufficiency score for a (question, evidence) pair.

        Args:
            question: The multi-hop question.
            accumulated_evidence: All retrieved text concatenated so far.
            question_id: Used for cache lookup.  Optional.
            step: Retrieval loop index.  Used for cache lookup.  Optional.

        Returns:
            {
              "score": float,       # 0.0–1.0 sufficiency score
              "mode": str,          # "jev" | "transformers_nli" | "cosine_similarity_fallback" | "unavailable"
              "inference_time_s": float,
              "model": str,         # present for Jev: the versioned model id
            }
        """
        # Cache lookup.
        cache_key = None
        if question_id is not None and step is not None:
            cache_key = self._cache_key(question_id, step)
            if cache_key in self._cache:
                if self._mode != "jev":
                    return {
                        "score": self._cache[cache_key],
                        "mode": self._mode,
                        "inference_time_s": 0.0,
                        "cache_hit": True,
                    }
                stored = self._validated_jev_record(
                    self._cache[cache_key], question, accumulated_evidence, question_id, step
                )
                if stored is not None:
                    return {
                        "score": float(stored["score"]),
                        "mode": "jev",
                        "model": stored["model"],
                        "inference_time_s": 0.0,
                        "api_latency_s": stored.get("latency_s"),
                        "input_tokens": stored.get("input_tokens"),
                        "output_tokens": stored.get("output_tokens"),
                        "evidence_sha256": stored["evidence_sha256"],
                        "cache_hit": True,
                    }

        # Local models truncate to avoid OOM. Jev keeps the full evidence;
        # the API enforces its own context limit.
        if self._mode == "jev":
            evidence = accumulated_evidence
        else:
            evidence = accumulated_evidence[: self.max_evidence_chars]

        t0 = time.time()
        input_tokens = None
        output_tokens = None
        resolved_model = None

        if self._mode == "jev":
            jev = self._jev_score(question, evidence)
            raw_score = jev["score"]
            resolved_model = jev["model"]
            input_tokens = jev["input_tokens"]
            output_tokens = jev["output_tokens"]
        elif self._mode == "unavailable":
            raw_score = 0.5  # Uninformative default.
        elif self._mode == "transformers_nli":
            raw_score = self._nli_score(evidence, question)
        else:
            raw_score = self._cosine_score(evidence, question)

        elapsed = time.time() - t0

        result = {
            "score": raw_score,
            "mode": self._mode,
            "inference_time_s": elapsed,
            "cache_hit": False,
        }
        if resolved_model is not None:
            evidence_sha = jev_evidence_sha256(question, evidence)
            result["model"] = resolved_model
            result["input_tokens"] = input_tokens
            result["output_tokens"] = output_tokens
            result["evidence_sha256"] = evidence_sha
            if cache_key is not None:
                self._cache[cache_key] = {
                    "question_id": question_id,
                    "step": step,
                    "score": raw_score,
                    "model": resolved_model,
                    "requested_model": self.model_name,
                    "evidence_sha256": evidence_sha,
                    "latency_s": elapsed,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                }
        elif cache_key is not None:
            self._cache[cache_key] = raw_score
        return result

    def _nli_score(self, evidence: str, question: str) -> float:
        """NLI entailment score via transformers AutoModelForSequenceClassification.

        Input: (evidence as premise, question as hypothesis).
        Output: softmax entailment probability.

        LIMITATION: The question is treated as a hypothesis, not a declarative
        proposition.  This is an approximation of evidence sufficiency.
        """
        try:
            import torch
            inputs = self._tokenizer(
                evidence,
                question,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            with torch.no_grad():
                outputs = self._model(**inputs)
            logits = outputs.logits[0]  # shape: (3,) for NLI
            probs = torch.softmax(logits, dim=-1).tolist()
            # Standard NLI label order: contradiction=0, neutral=1, entailment=2
            # Verify using model config label map if available.
            label2id = getattr(self._model.config, "label2id", {})
            if label2id:
                ent_idx = label2id.get("entailment", label2id.get("ENTAILMENT", 2))
            else:
                ent_idx = 2  # Default assumption.
            entailment_prob = probs[ent_idx] if ent_idx < len(probs) else 0.5
            return float(entailment_prob)
        except Exception as exc:
            print(f"NLI scoring error: {exc}")
            return 0.5

    def _cosine_score(self, evidence: str, question: str) -> float:
        """Cosine similarity between evidence and question embeddings.

        LIMITATION: Measures topical overlap, not logical sufficiency.
        An uncalibrated cosine score is NOT a sufficiency probability.
        """
        try:
            import numpy as np
            embs = self._model.encode([evidence, question], convert_to_numpy=True)
            ev_emb = embs[0]
            q_emb = embs[1]
            norm_ev = np.linalg.norm(ev_emb)
            norm_q = np.linalg.norm(q_emb)
            if norm_ev == 0 or norm_q == 0:
                return 0.0
            cos = float(np.dot(ev_emb, q_emb) / (norm_ev * norm_q))
            # Shift from [-1,1] to [0,1].
            return (cos + 1.0) / 2.0
        except Exception as exc:
            print(f"Cosine scoring error: {exc}")
            return 0.5

    # ------------------------------------------------------------------
    # Batch scoring for a full trajectory
    # ------------------------------------------------------------------
    def score_trajectory(
        self,
        question: str,
        steps: list[dict[str, Any]],
        question_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Score every step in a trajectory.

        Args:
            question: The original question.
            steps: List of step dicts from trajectory_generator.
            question_id: Used for caching.

        Returns:
            List of score dicts (same length as steps), one per step.
        """
        results = []
        for step_dict in steps:
            result = self.score(
                question=question,
                accumulated_evidence=step_dict["accumulated_evidence"],
                question_id=question_id,
                step=step_dict["step"],
            )
            results.append(result)
        return results
