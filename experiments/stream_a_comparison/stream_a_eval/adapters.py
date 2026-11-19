"""Stream A model adapters.

MiniLM reuses ``SemanticVerifier._cosine_score`` via ``SemanticVerifier.score``
with caching disabled, so the numeric mapping stays (cosine + 1) / 2.

DeBERTa reads entailment, contradiction, and neutral from the model
``label2id`` map. The entailment probability is not treated as a calibrated
sufficiency probability. The oracle run is the only run that receives the
gold answer, and only as the span used to build a declarative hypothesis.

Qwen returns a categorical label. Invalid text is recorded and is not mapped
to SUFFICIENT.
"""

from __future__ import annotations

import gc
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from stream_a_eval.candidates import candidate_answers
from stream_a_eval.constants import (
    DEBERTA_MODEL,
    EVIDENCE_CHAR_LIMIT,
    MAX_CANDIDATES,
    MINILM_MODEL,
    QWEN_MODEL,
    SEED,
)
from stream_a_eval.hypothesis import build_hypothesis
from stream_a_eval.parsing import parse_sufficiency_output

QWEN_INSTRUCTION = """You are evaluating evidence sufficiency for multi-hop question answering.

Determine whether the provided evidence contains all information needed to answer the question.

Do not answer based on your own background knowledge.

Only use the supplied evidence.

Return exactly one JSON object and nothing else, of the form {"label": "SUFFICIENT"}, {"label": "INSUFFICIENT"}, or {"label": "UNCERTAIN"}.

SUFFICIENT — The evidence contains the necessary facts and relationships to answer the complete question.

INSUFFICIENT — One or more required facts or relationships are missing.

UNCERTAIN — The evidence is ambiguous, contradictory, or cannot be reliably assessed."""


def process_rss_mb() -> float | None:
    """Current process resident set size in megabytes, via ``ps``."""
    try:
        output = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            text=True,
        )
        kb = float(output.strip().splitlines()[0])
        return kb / 1024.0
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        return None


def torch_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sync(device) -> None:
    if device is not None and getattr(device, "type", None) == "cuda":
        import torch

        torch.cuda.synchronize(device)


def softmax_labels(logits: list[float], label2id: dict[str, int]) -> dict[str, float]:
    """Map classification logits to label probabilities using ``label2id``.

    The entailment index is whatever ``label2id`` says. It is not assumed
    to be 2.
    """
    import math

    if not logits:
        raise ValueError("logits are empty")
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    probs = [value / total for value in exps]
    output: dict[str, float] = {}
    for name, index in label2id.items():
        if index < 0 or index >= len(probs):
            raise ValueError(f"label index {index} for {name} is outside logits")
        output[name.lower()] = probs[index]
    return output


def _parameter_count(module) -> int | None:
    if module is None or not hasattr(module, "parameters"):
        return None
    return int(sum(parameter.numel() for parameter in module.parameters()))


def release_memory(scorer: Any) -> None:
    """Drop a scorer and collect cyclic garbage before the next model."""
    if hasattr(scorer, "close"):
        scorer.close()
    del scorer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


class MiniLMScorer:
    """Existing PoC cosine baseline, without the production score cache."""

    model_name = MINILM_MODEL
    evaluation_mode = "minilm_cosine"
    uses_gold_answer = False

    def __init__(self) -> None:
        from src.semantic_verifier import SemanticVerifier

        started = time.perf_counter()
        self.verifier = SemanticVerifier(
            model_name=SemanticVerifier.COSINE_MODEL,
            cache_dir=None,
            max_evidence_chars=EVIDENCE_CHAR_LIMIT,
        )
        self.load_time_s = time.perf_counter() - started
        self.mode = self.verifier._mode
        snapshot = SemanticVerifier._find_local_snapshot(SemanticVerifier.COSINE_MODEL)
        self.revision = Path(snapshot).name if snapshot else "unknown"
        self.parameter_count = _parameter_count(self.verifier._model)
        if self.mode == "unavailable":
            raise RuntimeError(
                "MiniLM weights could not be loaded. Refusing to fill scores with 0.5."
            )

    def score_one(self, question: str, evidence: str) -> dict[str, Any]:
        """Score topical similarity. The gold answer is not an argument."""
        started = time.perf_counter()
        result = self.verifier.score(question, evidence)
        latency_ms = (time.perf_counter() - started) * 1000.0
        if result.get("cache_hit"):
            raise RuntimeError(
                "MiniLM returned a cache hit. This comparison requires uncached inference."
            )
        error = None
        if result.get("mode") != "cosine_similarity_fallback":
            error = f"unexpected_mode:{result.get('mode')}"
        return {
            "raw_score": float(result["score"]),
            "predicted_label": None,
            "latency_ms": latency_ms,
            "error": error,
            "uses_gold_answer": False,
            "hypothesis": None,
            "conversion_method": None,
            "entailment": None,
            "contradiction": None,
            "neutral": None,
            "candidate_answer": None,
            "raw_output": None,
            "scored": error is None,
        }

    def close(self) -> None:
        self.verifier._model = None
        self.verifier = None


class DebertaNLIScorer:
    """cross-encoder/nli-deberta-v3-small with an explicit label map."""

    model_name = DEBERTA_MODEL

    def __init__(self, snapshot_dir: Path | None, nlp) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch_device()
        self.nlp = nlp
        started = time.perf_counter()
        source: str | Path = snapshot_dir if snapshot_dir and snapshot_dir.exists() else DEBERTA_MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForSequenceClassification.from_pretrained(source)
        self.model.to(self.device)
        self.model.eval()
        self.load_time_s = time.perf_counter() - started
        label2id = getattr(self.model.config, "label2id", None) or {}
        self.label2id = {str(name).lower(): int(index) for name, index in label2id.items()}
        missing = {"entailment", "contradiction", "neutral"} - set(self.label2id)
        if missing:
            raise RuntimeError(
                f"DeBERTa label2id is missing {sorted(missing)}. "
                f"Found {self.label2id}. Refusing to assume entailment is index 2."
            )
        self.revision = getattr(self.model.config, "_commit_hash", None) or (
            snapshot_dir.name if snapshot_dir else "unknown"
        )
        self.parameter_count = _parameter_count(self.model)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def _forward(self, evidence: str, hypothesis: str) -> tuple[dict[str, float], float]:
        import torch

        inputs = self.tokenizer(
            evidence,
            hypothesis,
            return_tensors="pt",
            truncation="only_first",
            max_length=512,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        _sync(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0].detach().float().cpu().tolist()
        _sync(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        return softmax_labels(logits, self.label2id), latency_ms

    def score_oracle(self, question: str, evidence: str, gold_answer: str) -> dict[str, Any]:
        """Oracle-answer-conditioned NLI. This method is allowed to see the gold answer."""
        started = time.perf_counter()
        built = build_hypothesis(question, gold_answer, self.nlp)
        if not built.constructed:
            return _empty_nli(
                error=f"unsupported_hypothesis:{built.reason}",
                uses_gold_answer=True,
                conversion_method=built.method,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        assert built.hypothesis is not None
        probs, _forward_ms = self._forward(evidence, built.hypothesis)
        return _nli_row(
            probs,
            latency_ms=(time.perf_counter() - started) * 1000.0,
            hypothesis=built.hypothesis,
            conversion_method=built.method,
            uses_gold_answer=True,
            candidate_answer=None,
        )

    def score_non_oracle(self, question: str, evidence: str) -> dict[str, Any]:
        """NLI over candidates taken from the retrieved evidence. No gold answer."""
        started = time.perf_counter()
        candidates = candidate_answers(
            evidence, question, self.nlp, limit=MAX_CANDIDATES
        )
        best: dict[str, Any] | None = None
        for candidate in candidates:
            built = build_hypothesis(question, candidate, self.nlp)
            if not built.constructed or not built.hypothesis:
                continue
            probs, _forward_ms = self._forward(evidence, built.hypothesis)
            row = _nli_row(
                probs,
                latency_ms=0.0,
                hypothesis=built.hypothesis,
                conversion_method=built.method,
                uses_gold_answer=False,
                candidate_answer=candidate,
            )
            if best is None or row["entailment"] > best["entailment"]:
                best = row
        if best is None:
            return _empty_nli(
                error="unsupported_hypothesis:no_candidate",
                uses_gold_answer=False,
                conversion_method="unsupported",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        best["latency_ms"] = (time.perf_counter() - started) * 1000.0
        return best

    def close(self) -> None:
        self.model = None
        self.tokenizer = None


class QwenSufficiencyScorer:
    """Qwen2.5-0.5B-Instruct categorical sufficiency classifier."""

    model_name = QWEN_MODEL
    evaluation_mode = "qwen_categorical"
    uses_gold_answer = False

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch_device()
        torch.manual_seed(SEED)
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL,
            dtype=torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()
        self.load_time_s = time.perf_counter() - started
        self.revision = getattr(self.model.config, "_commit_hash", None) or hub_revision(QWEN_MODEL)
        self.parameter_count = _parameter_count(self.model)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def score_one(self, question: str, evidence: str) -> dict[str, Any]:
        """Classify sufficiency from the question and evidence only."""
        import torch

        messages = [
            {"role": "system", "content": QWEN_INSTRUCTION},
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nEvidence:\n{evidence}",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])
        _sync(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        _sync(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        new_tokens = generated[0][input_len:]
        raw_output = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        label, error = parse_sufficiency_output(raw_output)
        return {
            "raw_score": None,
            "predicted_label": label,
            "latency_ms": latency_ms,
            "error": error,
            "uses_gold_answer": False,
            "hypothesis": None,
            "conversion_method": None,
            "entailment": None,
            "contradiction": None,
            "neutral": None,
            "candidate_answer": None,
            "raw_output": raw_output,
            "scored": True,
        }

    def close(self) -> None:
        self.model = None
        self.tokenizer = None


def _nli_row(
    probs: dict[str, float],
    *,
    latency_ms: float,
    hypothesis: str,
    conversion_method: str,
    uses_gold_answer: bool,
    candidate_answer: str | None,
) -> dict[str, Any]:
    return {
        "raw_score": probs["entailment"],
        "predicted_label": None,
        "latency_ms": latency_ms,
        "error": None,
        "uses_gold_answer": uses_gold_answer,
        "hypothesis": hypothesis,
        "conversion_method": conversion_method,
        "entailment": probs["entailment"],
        "contradiction": probs["contradiction"],
        "neutral": probs["neutral"],
        "candidate_answer": candidate_answer,
        "raw_output": None,
        "scored": True,
    }


def _empty_nli(
    *,
    error: str,
    uses_gold_answer: bool,
    conversion_method: str,
    latency_ms: float,
) -> dict[str, Any]:
    return {
        "raw_score": None,
        "predicted_label": None,
        "latency_ms": latency_ms,
        "error": error,
        "uses_gold_answer": uses_gold_answer,
        "hypothesis": None,
        "conversion_method": conversion_method,
        "entailment": None,
        "contradiction": None,
        "neutral": None,
        "candidate_answer": None,
        "raw_output": None,
        "scored": False,
    }


def hub_revision(model_name: str) -> str:
    """Commit hash recorded in the local Hugging Face cache, if present."""
    ref = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / ("models--" + model_name.replace("/", "--"))
        / "refs"
        / "main"
    )
    if ref.exists():
        text = ref.read_text(encoding="utf-8").strip()
        if text:
            return text
    return "unknown"


def local_deberta_snapshot(poc_dir: Path) -> Path | None:
    root = (
        poc_dir
        / "data"
        / "hf_cache"
        / "models--cross-encoder--nli-deberta-v3-small"
        / "snapshots"
    )
    if not root.exists():
        return None
    snapshots = sorted(path for path in root.iterdir() if path.is_dir())
    if not snapshots:
        return None
    return snapshots[-1]
