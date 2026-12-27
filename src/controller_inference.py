"""Frozen controller inference for later live iterative retrieval.

The interface loads a machine-readable controller configuration and returns a
STOP/CONTINUE decision from runtime-available fields only. Gold answers,
supporting facts, validation labels, future retrieval results, and the
experimental retrieval condition are not required.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.controller_features import (
    SELECTED_STREAM_B_FEATURES,
    reject_forbidden_controller_inputs,
)
from src.controller_model import FittedController, RawScoreController
from src.controller_rules import RuleController, make_rule_controller
from src.development_trajectories import resolve_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FROZEN_CONFIG = (
    ROOT / "outputs" / "expanded" / "final_controller" / "final_controller_config.json"
)

TERMINATION_CONTROLLER_STOP = "controller_stop"
TERMINATION_BUDGET = "retrieval_budget_exhausted"
TERMINATION_NO_EVIDENCE = "no_additional_retrievable_evidence"
TERMINATION_ERROR = "retrieval_error"


def load_final_controller_config(
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_FROZEN_CONFIG
    if not path.is_absolute():
        path = resolve_path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sealed_fresh_test_used"):
        raise RuntimeError("Frozen controller config must not depend on the sealed test.")
    return payload


def _policy_entry(config: dict[str, Any], policy_name: str | None) -> dict[str, Any]:
    name = policy_name or config.get("default_policy")
    policies = config.get("policies") or {}
    if name not in policies:
        raise KeyError(f"Unknown controller policy: {name}")
    return policies[name]


def load_policy(policy: dict[str, Any]):
    kind = policy["kind"]
    artifact = policy.get("artifact_dir")
    if kind == "raw_threshold":
        return RawScoreController(float(policy["threshold"]))
    if kind in {"logistic_regression", "decision_tree", "gradient_boosting"}:
        controller = FittedController.load(resolve_path(artifact))
        controller.threshold = float(policy["threshold"])
        return controller
    if kind == "rule_based":
        spec = json.loads((resolve_path(artifact) / "rules.json").read_text(encoding="utf-8"))
        return make_rule_controller(spec)
    raise ValueError(f"Unsupported controller kind: {kind}")


def _runtime_stream_b(retrieval_state: dict[str, Any]) -> dict[str, float]:
    payload = dict(retrieval_state.get("stream_b_features") or {})
    reject_forbidden_controller_inputs(payload)
    reject_forbidden_controller_inputs(
        {
            key: retrieval_state[key]
            for key in retrieval_state
            if key
            in {
                "answer",
                "gold_answer",
                "supporting_facts",
                "label",
                "evidence_sufficient",
                "condition",
            }
        }
    )
    return payload


def predict_stop(
    retrieval_state: dict[str, Any],
    controller_config: dict[str, Any] | str | Path | None = None,
    policy_name: str | None = None,
) -> dict[str, Any]:
    if controller_config is None or isinstance(controller_config, (str, Path)):
        config = load_final_controller_config(controller_config)
    else:
        config = controller_config
    policy = _policy_entry(config, policy_name)
    loaded = load_policy(policy)
    stream_b = _runtime_stream_b(retrieval_state)
    jev_score = retrieval_state.get("jev_score")
    step = retrieval_state.get("retrieval_step", retrieval_state.get("step"))
    history = list(retrieval_state.get("retrieval_history") or retrieval_state.get("history") or [])
    max_budget = int(
        retrieval_state.get("max_retrieval_budget")
        or config.get("retrieval_budget", 6)
    )

    if isinstance(loaded, RuleController):
        state = {
            "jev_score": jev_score,
            "retrieval_step": step,
            "stream_b_features": stream_b,
            "max_retrieval_budget": max_budget,
            "history": history,
        }
        result = loaded.decide(state, history)
        result["policy_name"] = policy["policy_name"]
        result["termination_reason_if_stop"] = TERMINATION_CONTROLLER_STOP
        return result

    prediction = loaded.predict_stop(jev_score, stream_b, step)
    decision = prediction["decision"]
    return {
        "controller_id": policy.get("controller_id") or prediction.get("config_id"),
        "policy_name": policy["policy_name"],
        "stop_probability": prediction.get("stop_probability"),
        "decision_score": prediction.get("stop_probability"),
        "decision_score_is_probability": True,
        "decision": decision,
        "threshold": prediction.get("threshold"),
        "rule_configuration": None,
        "decision_reason": (
            f"stop_probability>={float(prediction['threshold']):.2f}"
            if decision == "STOP"
            else f"stop_probability<{float(prediction['threshold']):.2f}"
        ),
        "stream_a_score": None if jev_score is None else float(jev_score),
        "stream_b_diagnostics": {
            name: stream_b[name] for name in SELECTED_STREAM_B_FEATURES if name in stream_b
        },
        "feature_values": prediction.get("feature_values"),
        "model_type": prediction.get("model_type"),
        "termination_reason_if_stop": TERMINATION_CONTROLLER_STOP,
        "max_retrieval_budget": max_budget,
    }


def classify_termination(
    *,
    issued_stop: bool,
    executed_steps: int,
    max_retrieval_budget: int,
    additional_evidence_available: bool,
    retrieval_error: bool = False,
) -> str:
    if retrieval_error:
        return TERMINATION_ERROR
    if issued_stop:
        return TERMINATION_CONTROLLER_STOP
    if not additional_evidence_available:
        return TERMINATION_NO_EVIDENCE
    if executed_steps >= max_retrieval_budget:
        return TERMINATION_BUDGET
    return TERMINATION_NO_EVIDENCE
