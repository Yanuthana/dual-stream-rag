"""Generate, cache, and validate Stream A JEV scores for development trajectories.

This module scores frozen retrieval states. It does not regenerate retrieval,
change labels, load the sealed fresh test, fine-tune JEV, or train a controller.

Runtime inference records stay separate from supervision-only labels. Gold
answers, supporting facts, sufficiency labels, retrieval-condition names, and
ranking-noise values are never placed in a JEV input.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

from src.development_trajectories import (
    assert_not_sealed,
    load_config as load_trajectory_config,
    load_jsonl,
    load_split_ids,
    resolve_path,
    select_pilot_records,
    sha256_file,
    sha256_text,
    write_json,
)
from src.data_loader import load_gold_json
from src.semantic_verifier import (
    _JEV_SUFFICIENT_FALSE,
    _JEV_SUFFICIENT_INSTRUCTIONS,
    _JEV_SUFFICIENT_TRUE,
    is_jev_model,
    jev_evidence_sha256,
)

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("normal", "distractor", "ranking_degraded")
SPLITS = ("train", "validation")
FORBIDDEN_INPUT_KEYS = {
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
    "condition",
    "retrieval_condition",
    "ranking_noise",
    "ranking_scores",
    "ranking_perturbed",
    "ranking_mechanism",
}


def load_score_config(config_path: str | Path = "data/expanded/jev_score_config.yaml") -> dict[str, Any]:
    path = resolve_path(config_path)
    cfg = load_trajectory_config(path)
    cfg["_score_config_path"] = str(path)
    cfg["_score_config_sha256"] = sha256_file(path)
    return cfg


def output_root(cfg: dict[str, Any]) -> Path:
    return resolve_path(cfg["outputs"]["root"])


def state_id(split: str, condition: str, question_id: str, step: int) -> str:
    return f"{split}|{condition}|{question_id}|{step}"


def trajectory_paths(cfg: dict[str, Any], split: str, condition: str) -> dict[str, Path]:
    root = resolve_path(cfg["trajectory_root"])
    base = root / split / condition
    return {
        "trajectories": base / "trajectories.jsonl",
        "labels": base / "labels.jsonl",
    }


def score_paths(cfg: dict[str, Any], split: str, condition: str) -> dict[str, Path]:
    root = output_root(cfg)
    base = root / split / condition
    return {
        "scores": base / "scores.jsonl",
        "inputs": base / "inputs.jsonl",
        "checkpoint": base / "checkpoint.json",
    }


def cache_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    root = output_root(cfg) / "cache"
    return {
        "inference": root / "inference.jsonl",
        "failures": root / "failures.jsonl",
        "index": root / "inference_index.json",
        "checkpoint": root / "checkpoint.json",
    }


def load_env_api_key(root: Path = ROOT) -> str:
    """Load TYPESAFE_API_KEY from the environment or the local .env file."""
    current = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if current:
        return current
    env_path = root / ".env"
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if line.startswith("TYPESAFE_API_KEY="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
                if value:
                    os.environ["TYPESAFE_API_KEY"] = value
                    return value
    raise RuntimeError(
        "TYPESAFE_API_KEY is not set. Stream A JEV scoring requires the TypeSafe API key."
    )


def assert_development_only(cfg: dict[str, Any]) -> None:
    sealed = resolve_path(cfg["data"]["sealed_fresh_test"])
    if "sealed" not in sealed.parts:
        raise RuntimeError("Configured fresh-test path is not under a sealed directory.")
    for key in ("train_json", "validation_json", "split_manifest"):
        assert_not_sealed(resolve_path(cfg["data"][key]))
    assert_not_sealed(resolve_path(cfg["trajectory_root"]))


def load_development_question_ids(cfg: dict[str, Any]) -> dict[str, list[str]]:
    assert_development_only(cfg)
    ids = load_split_ids(resolve_path(cfg["data"]["split_manifest"]))
    if len(ids["train"]) != cfg["expected_questions"]["train"]:
        raise RuntimeError("Unexpected training question count.")
    if len(ids["validation"]) != cfg["expected_questions"]["validation"]:
        raise RuntimeError("Unexpected validation question count.")
    return ids


def load_pilot_question_ids(cfg: dict[str, Any]) -> list[str]:
    records = load_gold_json(resolve_path(cfg["data"]["train_json"]))
    selected = select_pilot_records(
        records,
        n_bridge=int(cfg["pilot"]["n_bridge"]),
        n_comparison=int(cfg["pilot"]["n_comparison"]),
    )
    return [record["_id"] for record in selected]


def reconstruct_accumulated_evidence(step: dict[str, Any]) -> str:
    sentences = step.get("accumulated_sentences") or []
    texts = []
    for item in sentences:
        if isinstance(item, dict):
            texts.append(str(item.get("text", "")))
        else:
            texts.append(str(item))
    if texts:
        return " ".join(texts)
    return str(step.get("accumulated_evidence", ""))


def build_jev_input(
    trajectory: dict[str, Any],
    step: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Build one JEV input from runtime retrieval fields only."""
    runtime = trajectory["runtime"]
    question = str(runtime["question"])
    evidence = reconstruct_accumulated_evidence(step)
    stored_evidence = str(step.get("accumulated_evidence", ""))
    if evidence != stored_evidence:
        raise RuntimeError(
            f"Accumulated evidence mismatch for {trajectory['question_id']} step {step['step']}."
        )

    sentence_ids = list(step.get("accumulated_sentence_ids") or [])
    previously = list(step.get("previously_accumulated_sentence_ids") or [])
    newly = list(step.get("newly_added_sentence_ids") or [])
    if previously and sentence_ids[: len(previously)] != previously:
        raise RuntimeError(
            f"Future or reordered evidence detected for {trajectory['question_id']} step {step['step']}."
        )
    if newly and not set(newly).issubset(set(sentence_ids)):
        raise RuntimeError(
            f"Newly added sentence ids are not in the current state for "
            f"{trajectory['question_id']} step {step['step']}."
        )

    payload = {
        "question": question,
        "paragraphs": evidence,
    }
    leaked = sorted(FORBIDDEN_INPUT_KEYS.intersection(payload))
    if leaked:
        raise RuntimeError(f"Forbidden keys entered the JEV payload: {leaked}")

    input_hash = jev_evidence_sha256(question, evidence)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "question_id": trajectory["question_id"],
        "split": trajectory["split"],
        "condition": trajectory["condition"],
        "step": int(step["step"]),
        "state_id": state_id(
            trajectory["split"], trajectory["condition"], trajectory["question_id"], int(step["step"])
        ),
        "trajectory_config_version": trajectory.get("retrieval_config_id"),
        "score_config_id": cfg["score_config_id"],
        "input_preparation_version": cfg["input_preparation_version"],
        "question": question,
        "paragraphs": evidence,
        "n_accumulated_sentences": len(sentence_ids),
        "n_selected_sentences": len(sentence_ids),
        "selected_sentence_ids": sentence_ids,
        "sentence_selection_applied": False,
        "truncation_applied": False,
        "input_hash": input_hash,
        "canonical_input_sha256": sha256_text(canonical),
        "state_checksum": sha256_text(
            json.dumps(
                {
                    "question_id": trajectory["question_id"],
                    "step": int(step["step"]),
                    "accumulated_sentence_ids": sentence_ids,
                    "accumulated_evidence": evidence,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        ),
        "model_input": payload,
    }


def iter_runtime_states(
    cfg: dict[str, Any],
    split: str,
    condition: str,
    question_ids: set[str] | None = None,
) -> Iterable[tuple[dict[str, Any], dict[str, Any]]]:
    path = trajectory_paths(cfg, split, condition)["trajectories"]
    assert_not_sealed(path)
    for trajectory in load_jsonl(path):
        if trajectory.get("split") != split or trajectory.get("condition") != condition:
            raise RuntimeError(f"Trajectory split/condition mismatch in {path}.")
        if question_ids is not None and trajectory["question_id"] not in question_ids:
            continue
        if trajectory["runtime"].get("failure"):
            raise RuntimeError(f"Trajectory {trajectory['question_id']} has a retrieval failure.")
        for step in trajectory["runtime"]["steps"]:
            yield trajectory, step


def load_label_index(cfg: dict[str, Any], split: str, condition: str) -> dict[str, dict[str, Any]]:
    path = trajectory_paths(cfg, split, condition)["labels"]
    assert_not_sealed(path)
    index = {}
    for row in load_jsonl(path):
        index[row["question_id"]] = row
    return index


class InferenceCache:
    """Append-only, content-addressed JEV inference cache."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.paths = cache_paths(cfg)
        self.paths["inference"].parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.records: dict[str, dict[str, Any]] = {}
        self.state_records: dict[str, dict[str, Any]] = {}
        self._load()

    def compatibility_key(self, input_hash: str) -> str:
        model = self.cfg["stream_a"]["expected_response_model"]
        prep = self.cfg["input_preparation_version"]
        return f"{model}|{prep}|{input_hash}"

    def _compatible(self, record: dict[str, Any]) -> bool:
        if record.get("status") != "success":
            return False
        if record.get("model") != self.cfg["stream_a"]["expected_response_model"]:
            return False
        if record.get("input_preparation_version") != self.cfg["input_preparation_version"]:
            return False
        if record.get("score_config_id") != self.cfg["score_config_id"]:
            return False
        score = record.get("interpreted_score")
        return isinstance(score, (int, float)) and 0.0 <= float(score) <= 1.0

    def _load(self) -> None:
        if self.paths["inference"].exists():
            for record in load_jsonl(self.paths["inference"]):
                key = record.get("compatibility_key")
                if not key:
                    continue
                existing = self.records.get(key)
                if existing and existing.get("status") == "success" and record.get("status") != "success":
                    continue
                if existing and existing.get("status") == "success" and record.get("status") == "success":
                    if existing.get("interpreted_score") != record.get("interpreted_score"):
                        raise RuntimeError(f"Conflicting successful cache records for {key}.")
                    continue
                self.records[key] = record
        for split in SPLITS:
            for condition in CONDITIONS:
                path = score_paths(self.cfg, split, condition)["scores"]
                if not path.exists():
                    continue
                for record in load_jsonl(path):
                    sid = record.get("state_id")
                    if not sid:
                        continue
                    existing = self.state_records.get(sid)
                    if existing and existing.get("status") == "success" and record.get("status") != "success":
                        continue
                    self.state_records[sid] = record

    def lookup_inference(self, input_hash: str) -> dict[str, Any] | None:
        with self._lock:
            record = self.records.get(self.compatibility_key(input_hash))
            if record and self._compatible(record):
                return record
            return None

    def lookup_state(self, sid: str, input_hash: str) -> dict[str, Any] | None:
        with self._lock:
            record = self.state_records.get(sid)
            if not record or record.get("status") != "success":
                return None
            if record.get("input_hash") != input_hash:
                return None
            if record.get("model") != self.cfg["stream_a"]["expected_response_model"]:
                return None
            if record.get("input_preparation_version") != self.cfg["input_preparation_version"]:
                return None
            return record

    def append_inference(self, record: dict[str, Any]) -> None:
        with self._lock:
            key = record["compatibility_key"]
            existing = self.records.get(key)
            if existing and existing.get("status") == "success":
                if record.get("status") == "success" and existing.get("interpreted_score") != record.get(
                    "interpreted_score"
                ):
                    raise RuntimeError(f"Refusing to overwrite successful inference {key}.")
                return
            self.records[key] = record
            _append_jsonl(self.paths["inference"], record)
            if record.get("status") != "success":
                _append_jsonl(self.paths["failures"], record)

    def append_state(self, split: str, condition: str, record: dict[str, Any]) -> None:
        with self._lock:
            sid = record["state_id"]
            existing = self.state_records.get(sid)
            if existing and existing.get("status") == "success":
                if record.get("status") == "success" and (
                    existing.get("input_hash") != record.get("input_hash")
                    or existing.get("interpreted_score") != record.get("interpreted_score")
                ):
                    raise RuntimeError(f"Refusing duplicate conflicting state record {sid}.")
                return
            self.state_records[sid] = record
            _append_jsonl(score_paths(self.cfg, split, condition)["scores"], record)

    def write_index(self) -> None:
        with self._lock:
            records = list(self.records.values())
            n_state_records = len(self.state_records)
        payload = {
            "n_inference_records": len(records),
            "n_success": sum(1 for row in records if row.get("status") == "success"),
            "n_failed": sum(1 for row in records if row.get("status") != "success"),
            "n_state_records": n_state_records,
            "score_config_id": self.cfg["score_config_id"],
            "model": self.cfg["stream_a"]["expected_response_model"],
            "input_preparation_version": self.cfg["input_preparation_version"],
        }
        write_json(self.paths["index"], payload)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def load_historical_compatible_scores(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return historical JEV scores keyed by evidence hash when compatible."""
    if not cfg["cache"].get("reuse_historical_if_hash_and_model_match", False):
        return {}
    path = resolve_path(cfg["cache"]["historical_jev_cache"])
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    expected_model = cfg["stream_a"]["expected_response_model"]
    compatible = {}
    for record in raw.values():
        if not isinstance(record, dict):
            continue
        model = str(record.get("model", ""))
        if model != expected_model or "nano" in model.lower():
            continue
        digest = record.get("evidence_sha256")
        score = record.get("score")
        if not digest or not isinstance(score, (int, float)):
            continue
        if not 0.0 <= float(score) <= 1.0:
            continue
        compatible[digest] = record
    return compatible


class JevClient:
    """Thin TypeSafe JEV client that refuses Nano-JEV and unexpected model ids."""

    def __init__(self, cfg: dict[str, Any], client: Any | None = None) -> None:
        self.cfg = cfg
        self.model = cfg["stream_a"]["model"]
        self.expected = cfg["stream_a"]["expected_response_model"]
        if client is None:
            load_env_api_key()
            from typesafe_sdk import TypeSafeClient

            self._client = TypeSafeClient(model=self.model)
            self._owns_client = True
        else:
            self._client = client
            self._owns_client = False

    def close(self) -> None:
        if self._owns_client and hasattr(self._client, "close"):
            self._client.close()

    def score(self, question: str, evidence: str) -> dict[str, Any]:
        from typesafe_sdk import Noul, NoulCriteria, TypeSafeError

        state = {"question": question, "paragraphs": evidence}
        noul = Noul(
            instructions=_JEV_SUFFICIENT_INSTRUCTIONS,
            criteria=NoulCriteria(
                true=_JEV_SUFFICIENT_TRUE,
                false=_JEV_SUFFICIENT_FALSE,
            ),
        )
        started = time.perf_counter()
        try:
            response = self._client.system_one(
                state=state,
                questions={"sufficient": noul},
                model=self.model,
            )
        except TypeSafeError:
            raise
        latency = time.perf_counter() - started
        resolved = str(response.model)
        if "nano" in resolved.lower() or not is_jev_model(resolved):
            raise RuntimeError(f"Unexpected JEV model id '{resolved}'.")
        if resolved != self.expected:
            raise RuntimeError(
                f"JEV resolved to '{resolved}', expected frozen model '{self.expected}'."
            )
        score = float(response.nouls["sufficient"].noul)
        if not 0.0 <= score <= 1.0:
            raise RuntimeError(f"JEV score out of range: {score}")
        usage = getattr(response, "usage", None)
        raw = {
            "model": resolved,
            "noul": score,
            "input_tokens": getattr(usage, "input_tokens", None) if usage else None,
            "output_tokens": getattr(usage, "output_tokens", None) if usage else None,
        }
        return {
            "raw_output": raw,
            "interpreted_score": score,
            "model": resolved,
            "latency_s": latency,
            "input_tokens": raw["input_tokens"],
            "output_tokens": raw["output_tokens"],
        }


def inference_record_from_result(
    cfg: dict[str, Any],
    jev_input: dict[str, Any],
    result: dict[str, Any] | None,
    *,
    status: str,
    source: str,
    error: str | None = None,
    cache_hit: bool = False,
) -> dict[str, Any]:
    input_hash = jev_input["input_hash"]
    record = {
        "compatibility_key": f"{cfg['stream_a']['expected_response_model']}|{cfg['input_preparation_version']}|{input_hash}",
        "input_hash": input_hash,
        "score_config_id": cfg["score_config_id"],
        "input_preparation_version": cfg["input_preparation_version"],
        "requested_model": cfg["stream_a"]["model"],
        "model": None if result is None else result.get("model"),
        "raw_output": None if result is None else result.get("raw_output"),
        "interpreted_score": None if result is None else result.get("interpreted_score"),
        "latency_s": None if result is None else result.get("latency_s"),
        "input_tokens": None if result is None else result.get("input_tokens"),
        "output_tokens": None if result is None else result.get("output_tokens"),
        "status": status,
        "error": error,
        "source": source,
        "cache_hit": cache_hit,
    }
    return record


def state_record_from_inference(
    cfg: dict[str, Any],
    jev_input: dict[str, Any],
    inference: dict[str, Any],
    trajectory_file_sha256: str,
) -> dict[str, Any]:
    return {
        "question_id": jev_input["question_id"],
        "split": jev_input["split"],
        "condition": jev_input["condition"],
        "step": jev_input["step"],
        "state_id": jev_input["state_id"],
        "trajectory_config_version": jev_input["trajectory_config_version"],
        "trajectory_file_sha256": trajectory_file_sha256,
        "state_checksum": jev_input["state_checksum"],
        "score_config_id": cfg["score_config_id"],
        "model": inference.get("model"),
        "requested_model": cfg["stream_a"]["model"],
        "input_preparation_version": cfg["input_preparation_version"],
        "input_hash": jev_input["input_hash"],
        "n_accumulated_sentences": jev_input["n_accumulated_sentences"],
        "n_selected_sentences": jev_input["n_selected_sentences"],
        "selected_sentence_ids": jev_input["selected_sentence_ids"],
        "sentence_selection_applied": jev_input["sentence_selection_applied"],
        "truncation_applied": jev_input["truncation_applied"],
        "input_tokens": inference.get("input_tokens"),
        "raw_output": inference.get("raw_output"),
        "interpreted_score": inference.get("interpreted_score"),
        "latency_s": inference.get("latency_s"),
        "status": inference.get("status"),
        "error": inference.get("error"),
        "source": inference.get("source"),
        "cache_hit": inference.get("cache_hit", False),
    }


def public_input_record(jev_input: dict[str, Any]) -> dict[str, Any]:
    """Provenance record without gold labels. The full text is stored for replay."""
    return {
        "state_id": jev_input["state_id"],
        "question_id": jev_input["question_id"],
        "split": jev_input["split"],
        "condition": jev_input["condition"],
        "step": jev_input["step"],
        "question": jev_input["question"],
        "paragraphs": jev_input["paragraphs"],
        "n_accumulated_sentences": jev_input["n_accumulated_sentences"],
        "n_selected_sentences": jev_input["n_selected_sentences"],
        "selected_sentence_ids": jev_input["selected_sentence_ids"],
        "sentence_selection_applied": jev_input["sentence_selection_applied"],
        "truncation_applied": jev_input["truncation_applied"],
        "input_hash": jev_input["input_hash"],
        "state_checksum": jev_input["state_checksum"],
        "input_preparation_version": jev_input["input_preparation_version"],
        "score_config_id": jev_input["score_config_id"],
    }


def score_states(
    cfg: dict[str, Any],
    jobs: list[tuple[str, str, set[str] | None]],
    *,
    client: Any | None = None,
    interrupt_after: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score retrieval states for the given (split, condition, question_ids) jobs."""
    cache = InferenceCache(cfg)
    historical = load_historical_compatible_scores(cfg)
    jev = JevClient(cfg, client=client)
    concurrency = int(cfg["cache"]["concurrency"])
    max_retries = int(cfg["cache"]["max_retries"])
    backoff = float(cfg["cache"]["retry_backoff_sec"])
    checkpoint_every = int(cfg["cache"]["checkpoint_every"])

    stats = {
        "expected_states": 0,
        "cache_hits": 0,
        "historical_hits": 0,
        "identical_input_reuse": 0,
        "new_inference_calls": 0,
        "failed": 0,
        "interrupted": False,
        "input_tokens": 0,
        "runtime_s": 0.0,
    }
    started = time.perf_counter()
    written_inputs: set[str] = set()
    pending: list[tuple[dict[str, Any], str]] = []

    def log(message: str) -> None:
        if progress:
            progress(message)

    try:
        for split, condition, question_ids in jobs:
            traj_sha = sha256_file(trajectory_paths(cfg, split, condition)["trajectories"])
            input_path = score_paths(cfg, split, condition)["inputs"]
            existing_inputs = {row["state_id"] for row in load_jsonl(input_path)} if input_path.exists() else set()
            for trajectory, step in iter_runtime_states(cfg, split, condition, question_ids):
                jev_input = build_jev_input(trajectory, step, cfg)
                stats["expected_states"] += 1
                if jev_input["state_id"] not in existing_inputs and jev_input["state_id"] not in written_inputs:
                    _append_jsonl(input_path, public_input_record(jev_input))
                    written_inputs.add(jev_input["state_id"])
                cached_state = cache.lookup_state(jev_input["state_id"], jev_input["input_hash"])
                if cached_state is not None:
                    stats["cache_hits"] += 1
                    continue
                pending.append((jev_input, traj_sha))

        log(f"Pending states requiring a score: {len(pending)}")

        def resolve_one(item: tuple[dict[str, Any], str]) -> dict[str, Any]:
            jev_input, traj_sha = item
            cached = cache.lookup_inference(jev_input["input_hash"])
            if cached is not None:
                reused = dict(cached)
                reused["cache_hit"] = True
                reused["source"] = "compatible_cache"
                return {
                    "jev_input": jev_input,
                    "traj_sha": traj_sha,
                    "inference": reused,
                    "kind": "cache",
                }
            historical_row = historical.get(jev_input["input_hash"])
            if historical_row is not None:
                result = {
                    "raw_output": {
                        "model": historical_row["model"],
                        "noul": float(historical_row["score"]),
                        "input_tokens": historical_row.get("input_tokens"),
                        "output_tokens": historical_row.get("output_tokens"),
                        "historical_question_id": historical_row.get("question_id"),
                        "historical_step": historical_row.get("step"),
                    },
                    "interpreted_score": float(historical_row["score"]),
                    "model": historical_row["model"],
                    "latency_s": historical_row.get("latency_s"),
                    "input_tokens": historical_row.get("input_tokens"),
                    "output_tokens": historical_row.get("output_tokens"),
                }
                inference = inference_record_from_result(
                    cfg,
                    jev_input,
                    result,
                    status="success",
                    source="historical_compatible_cache",
                    cache_hit=True,
                )
                cache.append_inference(inference)
                return {
                    "jev_input": jev_input,
                    "traj_sha": traj_sha,
                    "inference": inference,
                    "kind": "historical",
                }

            last_error = None
            for attempt in range(1, max_retries + 1):
                try:
                    result = jev.score(jev_input["question"], jev_input["paragraphs"])
                    inference = inference_record_from_result(
                        cfg,
                        jev_input,
                        result,
                        status="success",
                        source="api",
                        cache_hit=False,
                    )
                    cache.append_inference(inference)
                    return {
                        "jev_input": jev_input,
                        "traj_sha": traj_sha,
                        "inference": inference,
                        "kind": "api",
                    }
                except Exception as exc:  # noqa: BLE001 - record and retry temporary failures
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < max_retries:
                        time.sleep(backoff * attempt)
            inference = inference_record_from_result(
                cfg,
                jev_input,
                None,
                status="failed",
                source="api",
                error=last_error,
                cache_hit=False,
            )
            cache.append_inference(inference)
            return {
                "jev_input": jev_input,
                "traj_sha": traj_sha,
                "inference": inference,
                "kind": "failed",
            }

        completed = 0
        # Identical inputs must share one inference. Process unique hashes first
        # by grouping pending items, while still writing a record per state.
        groups: dict[str, list[tuple[dict[str, Any], str]]] = {}
        order: list[str] = []
        for item in pending:
            digest = item[0]["input_hash"]
            if digest not in groups:
                groups[digest] = []
                order.append(digest)
            groups[digest].append(item)

        def resolve_group(digest: str) -> list[dict[str, Any]]:
            items = groups[digest]
            first = resolve_one(items[0])
            resolved = [first]
            for extra in items[1:]:
                inference = dict(first["inference"])
                inference["cache_hit"] = True
                if first["kind"] == "api":
                    inference["source"] = "identical_input_reuse"
                resolved.append(
                    {
                        "jev_input": extra[0],
                        "traj_sha": extra[1],
                        "inference": inference,
                        "kind": "identical" if first["kind"] != "failed" else "failed",
                    }
                )
            return resolved

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = {pool.submit(resolve_group, digest): digest for digest in order}
            for future in as_completed(futures):
                resolved_rows = future.result()
                for row in resolved_rows:
                    record = state_record_from_inference(
                        cfg, row["jev_input"], row["inference"], row["traj_sha"]
                    )
                    cache.append_state(row["jev_input"]["split"], row["jev_input"]["condition"], record)
                    kind = row["kind"]
                    if kind == "cache":
                        stats["cache_hits"] += 1
                    elif kind == "historical":
                        stats["historical_hits"] += 1
                    elif kind == "identical":
                        stats["identical_input_reuse"] += 1
                    elif kind == "api":
                        stats["new_inference_calls"] += 1
                        if row["inference"].get("input_tokens"):
                            stats["input_tokens"] += int(row["inference"]["input_tokens"])
                    elif kind == "failed":
                        stats["failed"] += 1
                    completed += 1
                    if interrupt_after is not None and completed >= interrupt_after:
                        stats["interrupted"] = True
                        for pending_future in futures:
                            pending_future.cancel()
                        cache.write_index()
                        stats["runtime_s"] = time.perf_counter() - started
                        return stats
                    if completed % checkpoint_every == 0:
                        cache.write_index()
                        log(
                            f"Progress {completed}/{len(pending)} "
                            f"api={stats['new_inference_calls']} fail={stats['failed']}"
                        )
    finally:
        jev.close()
        cache.write_index()

    stats["runtime_s"] = time.perf_counter() - started
    return stats


def verify_preservation(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for relative, expected in cfg["preservation"]["prototype_files"].items():
        path = resolve_path(relative)
        actual = sha256_file(path) if path.exists() else None
        rows.append(
            {
                "file": relative,
                "expected": expected,
                "actual": actual,
                "status": "PASS" if actual == expected else "FAIL",
            }
        )
    manifest = json.loads(resolve_path(cfg["trajectory_manifest"]).read_text(encoding="utf-8"))
    for split in SPLITS:
        for condition in CONDITIONS:
            for filename in ("trajectories.jsonl", "labels.jsonl"):
                meta = manifest["files"][split][condition][filename]
                path = resolve_path(meta["path"])
                actual = sha256_file(path)
                rows.append(
                    {
                        "file": meta["path"],
                        "expected": meta["sha256"],
                        "actual": actual,
                        "status": "PASS" if actual == meta["sha256"] else "FAIL",
                    }
                )
    return rows
