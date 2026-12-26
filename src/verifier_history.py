"""Verifier-history features derived from cached Stream A JEV scores.

These features are not independent Stream B retrieval-trajectory signals.
They use only cached scores available at the current retrieval step. This
module never calls the JEV API.
"""

from __future__ import annotations

import math
from typing import Any

VERIFIER_HISTORY_FEATURE_NAMES = [
    "verifier_has_previous",
    "verifier_prev_score",
    "verifier_score_delta",
    "verifier_rolling_mean",
    "verifier_rolling_std",
    "verifier_max_so_far",
]


def _finite_score(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


class VerifierHistoryExtractor:
    """Incremental cached-score history for one trajectory."""

    def __init__(self, rolling_window: int = 3) -> None:
        self.rolling_window = rolling_window
        self.reset()

    def reset(self) -> None:
        self.scores: list[float] = []
        self.last_step = -1

    def update(self, step: int, score: float | None) -> dict[str, float]:
        if step != self.last_step + 1:
            raise ValueError(
                f"Verifier-history updates must be incremental. Expected step {self.last_step + 1}, got {step}."
            )
        current = _finite_score(score)
        previous = self.scores[-1] if self.scores else None
        history_including_current = list(self.scores)
        if current is not None:
            history_including_current.append(current)
        window = history_including_current[-self.rolling_window :]
        features = {
            "verifier_has_previous": 1.0 if previous is not None else 0.0,
            "verifier_prev_score": previous if previous is not None else 0.0,
            "verifier_score_delta": (
                (current - previous) if current is not None and previous is not None else 0.0
            ),
            "verifier_rolling_mean": _mean(window) if window else 0.0,
            "verifier_rolling_std": _std(window),
            "verifier_max_so_far": max(history_including_current) if history_including_current else 0.0,
        }
        if current is not None:
            self.scores.append(current)
        self.last_step = step
        return {name: float(features[name]) for name in VERIFIER_HISTORY_FEATURE_NAMES}


def extract_verifier_history(scores: list[float | None]) -> list[dict[str, float]]:
    extractor = VerifierHistoryExtractor()
    return [extractor.update(step, score) for step, score in enumerate(scores)]
