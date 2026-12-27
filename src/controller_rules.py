"""Lightweight rule-based stopping controllers for Stream C.

Rules use only runtime JEV scores, selected Stream B features, retrieval step,
remaining budget, and the current trajectory prefix. Gold labels, future
steps, and retrieval-condition names are never used. Rule scores are not
calibrated probabilities.
"""

from __future__ import annotations

from typing import Any, Callable

from src.controller_features import SELECTED_STREAM_B_FEATURES, reject_forbidden_controller_inputs


def _stream_b(state: dict[str, Any]) -> dict[str, float]:
    payload = dict(state.get("stream_b_features") or {})
    reject_forbidden_controller_inputs(payload)
    return {name: float(payload[name]) for name in SELECTED_STREAM_B_FEATURES if name in payload}


def _history_jev(history: list[dict[str, Any]]) -> list[float]:
    return [float(item["jev_score"]) for item in history]


def progress_ok(stream_b: dict[str, float], params: dict[str, Any]) -> bool:
    checks = []
    if "min_entities" in params:
        checks.append(stream_b.get("entity_accum_unique_count", 0.0) >= float(params["min_entities"]))
    if "min_titles" in params:
        checks.append(stream_b.get("n_unique_titles", 0.0) >= float(params["min_titles"]))
    if "min_keyword_coverage" in params:
        checks.append(
            stream_b.get("question_keyword_coverage", 0.0) >= float(params["min_keyword_coverage"])
        )
    if "min_bm25_ratio" in params:
        checks.append(
            stream_b.get("bm25_mean_ratio_to_first", 0.0) >= float(params["min_bm25_ratio"])
        )
    if not checks:
        return True
    mode = params.get("progress_mode", "all")
    if mode == "any":
        return any(checks)
    if mode == "majority":
        return sum(checks) >= (len(checks) / 2.0)
    return all(checks)


class RuleController:
    def __init__(
        self,
        *,
        strategy: str,
        params: dict[str, Any],
        config_id: str,
        uses_stream_b: bool,
        uses_jev: bool = True,
    ) -> None:
        self.strategy = strategy
        self.params = dict(params)
        self.config_id = config_id
        self.uses_stream_b = uses_stream_b
        self.uses_jev = uses_jev
        self.model_type = "rule_based"
        self.threshold = params.get("jev_threshold") or params.get("base_threshold")
        self.feature_names = ["jev_score"]
        if uses_stream_b:
            self.feature_names.extend(SELECTED_STREAM_B_FEATURES)
        if params.get("min_steps") is not None or strategy.startswith("min_steps"):
            self.feature_names.append("retrieval_step")

    def decide(self, state: dict[str, Any], history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        history = list(history or state.get("history") or [])
        jev = float(state["jev_score"])
        step = int(state["retrieval_step"])
        stream_b = _stream_b(state) if self.uses_stream_b or state.get("stream_b_features") else {}
        decision, reason, score = self._apply(jev, step, stream_b, history, state)
        return {
            "controller_id": self.config_id,
            "decision": decision,
            "decision_score": float(score),
            "decision_score_is_probability": False,
            "stop_probability": None,
            "threshold": self.threshold,
            "rule_configuration": {"strategy": self.strategy, "params": self.params},
            "decision_reason": reason,
            "stream_a_score": jev,
            "stream_b_diagnostics": stream_b,
            "model_type": self.model_type,
            "uses_stream_b": self.uses_stream_b,
        }

    def _apply(
        self,
        jev: float,
        step: int,
        stream_b: dict[str, float],
        history: list[dict[str, Any]],
        state: dict[str, Any],
    ) -> tuple[str, str, float]:
        params = self.params
        executed = step + 1
        min_steps = int(params.get("min_steps") or 1)
        if executed < min_steps:
            return "CONTINUE", f"minimum_steps_not_reached:{executed}<{min_steps}", jev

        if self.strategy in {"jev_threshold", "jev_only_safeguard"}:
            threshold = float(params["jev_threshold"])
            if jev >= threshold:
                return "STOP", f"jev>={threshold:.2f}", jev
            return "CONTINUE", f"jev<{threshold:.2f}", jev

        if self.strategy == "consecutive_jev":
            threshold = float(params["jev_threshold"])
            needed = int(params.get("consecutive", 2))
            recent = _history_jev(history) + [jev]
            if len(recent) >= needed and all(value >= threshold for value in recent[-needed:]):
                return "STOP", f"jev_stable_{needed}_steps>={threshold:.2f}", jev
            return "CONTINUE", "jev_not_stable_across_consecutive_steps", jev

        if self.strategy == "progress_verify":
            threshold = float(params["jev_threshold"])
            if jev < threshold:
                return "CONTINUE", f"jev<{threshold:.2f}", jev
            if progress_ok(stream_b, params):
                return "STOP", "jev_sufficient_and_progress_verified", jev
            return "CONTINUE", "jev_sufficient_but_progress_incomplete", jev

        if self.strategy == "two_level_jev":
            high = float(params["high_threshold"])
            mid = float(params["mid_threshold"])
            if jev >= high:
                if params.get("high_requires_progress"):
                    if progress_ok(stream_b, params):
                        return "STOP", f"high_jev>={high:.2f}_and_progress_ok", jev
                    return "CONTINUE", "high_jev_but_progress_incomplete", jev
                return "STOP", f"high_jev_bypass>={high:.2f}", jev
            if jev >= mid:
                if self.uses_stream_b:
                    if progress_ok(stream_b, params):
                        return "STOP", f"mid_jev>={mid:.2f}_and_progress_ok", jev
                    return "CONTINUE", "mid_jev_without_progress_support", jev
                return "STOP", f"mid_jev>={mid:.2f}", jev
            return "CONTINUE", f"low_jev<{mid:.2f}", jev

        if self.strategy == "adaptive_threshold":
            base = float(params["base_threshold"])
            bump = float(params.get("threshold_bump", 0.05))
            required = base
            weak = False
            if self.uses_stream_b:
                weak = not progress_ok(stream_b, params)
                if weak:
                    required = min(0.99, max(0.01, base + bump))
            if jev >= required:
                reason = (
                    f"jev>={required:.2f}_after_progress_adjustment"
                    if weak
                    else f"jev>={required:.2f}"
                )
                return "STOP", reason, jev
            return "CONTINUE", f"jev<{required:.2f}", jev

        if self.strategy == "diversity_safeguard":
            threshold = float(params["jev_threshold"])
            if jev < threshold:
                return "CONTINUE", f"jev<{threshold:.2f}", jev
            if progress_ok(stream_b, params):
                return "STOP", "jev_and_diversity_satisfied", jev
            return "CONTINUE", "diversity_safeguard_blocked_stop", jev

        raise ValueError(f"Unknown rule strategy: {self.strategy}")


def make_rule_controller(spec: dict[str, Any]) -> RuleController:
    return RuleController(
        strategy=spec["strategy"],
        params=spec["params"],
        config_id=spec["config_id"],
        uses_stream_b=bool(spec.get("uses_stream_b")),
        uses_jev=bool(spec.get("uses_jev", True)),
    )


def candidate_rule_specs(train_ranges: dict[str, Any]) -> list[dict[str, Any]]:
    features = train_ranges["features"]
    titles_q25 = features["n_unique_titles"]["sufficient_quantiles"].get("0.25", 3.0)
    titles_q50 = features["n_unique_titles"]["sufficient_quantiles"].get("0.5", 4.0)
    entities_q25 = features["entity_accum_unique_count"]["sufficient_quantiles"].get("0.25", 10.0)
    keyword_q25 = features["question_keyword_coverage"]["sufficient_quantiles"].get("0.25", 0.5)
    keyword_q50 = features["question_keyword_coverage"]["sufficient_quantiles"].get("0.5", 0.7)

    specs: list[dict[str, Any]] = []

    for threshold in (0.70, 0.76, 0.80, 0.85, 0.90):
        specs.append(
            {
                "config_id": f"rule_jev_{threshold:.2f}",
                "family": "jev_only_rule",
                "strategy": "jev_threshold",
                "uses_stream_b": False,
                "params": {"jev_threshold": threshold},
            }
        )

    for threshold in (0.70, 0.76, 0.80, 0.85):
        for min_steps in (2, 3):
            specs.append(
                {
                    "config_id": f"rule_jev_{threshold:.2f}_minsteps_{min_steps}",
                    "family": "jev_only_safeguard",
                    "strategy": "jev_only_safeguard",
                    "uses_stream_b": False,
                    "params": {"jev_threshold": threshold, "min_steps": min_steps},
                }
            )
            specs.append(
                {
                    "config_id": f"rule_progress_{threshold:.2f}_minsteps_{min_steps}",
                    "family": "strategy4_dual_safeguard",
                    "strategy": "progress_verify",
                    "uses_stream_b": True,
                    "params": {
                        "jev_threshold": threshold,
                        "min_steps": min_steps,
                        "min_titles": titles_q25,
                        "min_keyword_coverage": keyword_q25,
                        "progress_mode": "all",
                    },
                }
            )

    for threshold in (0.70, 0.76, 0.80, 0.85):
        specs.append(
            {
                "config_id": f"rule_consecutive_jev_{threshold:.2f}",
                "family": "jev_only_safeguard",
                "strategy": "consecutive_jev",
                "uses_stream_b": False,
                "params": {"jev_threshold": threshold, "consecutive": 2},
            }
        )
        specs.append(
            {
                "config_id": f"rule_progress_verify_{threshold:.2f}",
                "family": "strategy1_progress_verify",
                "strategy": "progress_verify",
                "uses_stream_b": True,
                "params": {
                    "jev_threshold": threshold,
                    "min_titles": titles_q25,
                    "min_entities": entities_q25,
                    "min_keyword_coverage": keyword_q25,
                    "progress_mode": "majority",
                },
            }
        )
        specs.append(
            {
                "config_id": f"rule_diversity_{threshold:.2f}",
                "family": "strategy4_dual_safeguard",
                "strategy": "diversity_safeguard",
                "uses_stream_b": True,
                "params": {
                    "jev_threshold": threshold,
                    "min_titles": titles_q50,
                    "progress_mode": "all",
                },
            }
        )

    for high in (0.88, 0.92, 0.95):
        for mid in (0.70, 0.76, 0.80):
            if mid >= high:
                continue
            specs.append(
                {
                    "config_id": f"rule_two_level_jevonly_{mid:.2f}_{high:.2f}",
                    "family": "strategy2_jev_only",
                    "strategy": "two_level_jev",
                    "uses_stream_b": False,
                    "params": {"high_threshold": high, "mid_threshold": mid},
                }
            )
            specs.append(
                {
                    "config_id": f"rule_two_level_dual_{mid:.2f}_{high:.2f}",
                    "family": "strategy2_two_level",
                    "strategy": "two_level_jev",
                    "uses_stream_b": True,
                    "params": {
                        "high_threshold": high,
                        "mid_threshold": mid,
                        "min_titles": titles_q25,
                        "min_keyword_coverage": keyword_q25,
                        "progress_mode": "all",
                    },
                }
            )
            specs.append(
                {
                    "config_id": f"rule_two_level_dual_nobypass_{mid:.2f}_{high:.2f}",
                    "family": "strategy2_two_level",
                    "strategy": "two_level_jev",
                    "uses_stream_b": True,
                    "params": {
                        "high_threshold": high,
                        "mid_threshold": mid,
                        "high_requires_progress": True,
                        "min_titles": titles_q25,
                        "min_keyword_coverage": keyword_q25,
                        "progress_mode": "all",
                    },
                }
            )

    for base in (0.70, 0.76, 0.80):
        for bump in (0.05, 0.10):
            specs.append(
                {
                    "config_id": f"rule_adaptive_jevonly_{base:.2f}_plus_{bump:.2f}",
                    "family": "strategy3_jev_only",
                    "strategy": "jev_threshold",
                    "uses_stream_b": False,
                    "params": {"jev_threshold": min(0.99, base + bump)},
                }
            )
            specs.append(
                {
                    "config_id": f"rule_adaptive_dual_{base:.2f}_bump_{bump:.2f}",
                    "family": "strategy3_adaptive",
                    "strategy": "adaptive_threshold",
                    "uses_stream_b": True,
                    "params": {
                        "base_threshold": base,
                        "threshold_bump": bump,
                        "min_titles": titles_q25,
                        "min_keyword_coverage": keyword_q50,
                        "progress_mode": "all",
                    },
                }
            )
    return specs


PolicyFn = Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]]
