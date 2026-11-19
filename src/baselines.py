"""baselines.py — Fixed stopping policies for comparison against the dual-stream controller.

Three baselines are implemented:

  Baseline A — Fixed Budget
    Always run all available steps.  This is NOT a controller — it represents
    the maximum retrieval cost and maximum achievable coverage within the saved
    trajectory.

  Baseline B — Semantic-Only
    Stop when the Stream A score reaches or exceeds a threshold selected on
    the validation set.  The threshold is NOT chosen after seeing test results.
    This baseline is clearly distinct from HALT; it uses a different model,
    dataset, and retrieval setup.

  Baseline C — Heuristic
    Stop when BOTH of the following hold:
      (1) The saturation flag is set (low recent information gain from Stream B).
      (2) The document overlap ratio is high enough (few new documents arriving).
    PLUS a semantic safety check: the Stream A score must be above a minimum.
    All three thresholds are chosen on the validation set.

    This baseline tests whether a simple rule-based combination outperforms
    the learned classifier.  If it does, the classifier adds no value.

INTEGRITY NOTE
--------------
Thresholds are selected using validation-set trajectories only.  The
sweep_threshold() function must only receive validation data.
"""

from __future__ import annotations

from typing import Any, Callable


# ---------------------------------------------------------------------------
# Helper: apply a stopping policy to a trajectory and return the stopping step
# ---------------------------------------------------------------------------
def apply_policy(
    trajectory_steps: list[dict[str, Any]],
    policy_fn: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """Apply a stopping policy to a trajectory.

    The policy function receives a step dict (with stream_a_score and
    stream_b_features pre-attached) and returns True to stop.

    Args:
        trajectory_steps: List of step dicts with "stream_a" and "stream_b" fields.
        policy_fn: Function(step_dict) -> bool.  Return True to stop.

    Returns:
        {
          "stopping_step": int,          # 0-based index of the chosen step
          "n_loops": int,                # number of loops performed (stopping_step + 1)
          "stopped_early": bool,         # True if stopped before the last available step
          "stopping_evidence": str,      # accumulated evidence at stopping step
          "stopping_label": dict,        # ground-truth label at stopping step
        }
    """
    last_step = trajectory_steps[-1]
    chosen = last_step  # Default: run to the end.

    for step_dict in trajectory_steps:
        if policy_fn(step_dict):
            chosen = step_dict
            break

    return {
        "stopping_step": chosen["step"],
        "n_loops": chosen["step"] + 1,
        "stopped_early": chosen["step"] < last_step["step"],
        "stopping_evidence": chosen["accumulated_evidence"],
        "stopping_label": chosen.get("label", {}),
    }


# ---------------------------------------------------------------------------
# Baseline A — Fixed Budget
# ---------------------------------------------------------------------------
class FixedBudgetBaseline:
    """Always use all available retrieval steps.

    This is the simplest possible policy.  It maximises evidence coverage
    but wastes retrieval budget.  Use it to measure the upper bound of
    coverage achievable within the saved trajectories.
    """

    name = "fixed_budget"

    def predict(self, trajectory_steps: list[dict[str, Any]]) -> dict[str, Any]:
        """Return the last available step."""
        last = trajectory_steps[-1]
        return {
            "stopping_step": last["step"],
            "n_loops": last["step"] + 1,
            "stopped_early": False,
            "stopping_evidence": last["accumulated_evidence"],
            "stopping_label": last.get("label", {}),
        }


# ---------------------------------------------------------------------------
# Baseline B — Semantic-Only
# ---------------------------------------------------------------------------
class SemanticOnlyBaseline:
    """Stop when the Stream A score meets or exceeds a threshold.

    The threshold is selected on the validation set.  Call sweep_threshold()
    before evaluating on test data.
    """

    name = "semantic_only"

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def predict(self, trajectory_steps: list[dict[str, Any]]) -> dict[str, Any]:
        def policy(step_dict: dict[str, Any]) -> bool:
            score = step_dict.get("stream_a", {}).get("score", 0.0)
            return score >= self.threshold

        return apply_policy(trajectory_steps, policy)

    def sweep_threshold(
        self,
        val_steps: list[dict[str, Any]],
        thresholds: list[float] | None = None,
        metric: str = "f1_stop",
    ) -> float:
        """Select the best threshold on validation data.

        Args:
            val_steps: Flat list of step dicts (from all validation trajectories).
            thresholds: Candidate thresholds to try.
            metric: Optimisation metric ("f1_stop" | "premature_rate").

        Returns:
            Best threshold value.
        """
        if thresholds is None:
            thresholds = [i / 20 for i in range(1, 20)]  # 0.05 … 0.95

        best_threshold = 0.5
        best_score = -1.0

        for t in thresholds:
            self.threshold = t
            # Collect per-question predictions and labels grouped by question.
            predictions = _collect_step_predictions(val_steps, lambda sd: (sd.get("stream_a", {}).get("score", 0.0) >= t))
            score = _compute_f1_stop(predictions) if metric == "f1_stop" else _compute_premature_rate(predictions)
            if score > best_score:
                best_score = score
                best_threshold = t

        self.threshold = best_threshold
        return best_threshold


# ---------------------------------------------------------------------------
# Baseline C — Heuristic
# ---------------------------------------------------------------------------
class HeuristicBaseline:
    """Rule-based stopping using Stream B features with a Stream A safety check.

    Stop when:
      saturation_flag == 1.0
      AND doc_overlap_ratio >= overlap_min
      AND stream_a_score >= min_semantic

    All three thresholds are tuned on the validation set.
    """

    name = "heuristic"

    def __init__(
        self,
        overlap_min: float = 0.5,
        min_semantic: float = 0.3,
    ) -> None:
        self.overlap_min = overlap_min
        self.min_semantic = min_semantic

    def predict(self, trajectory_steps: list[dict[str, Any]]) -> dict[str, Any]:
        def policy(step_dict: dict[str, Any]) -> bool:
            sb = step_dict.get("stream_b", {})
            sa_score = step_dict.get("stream_a", {}).get("score", 0.0)
            saturated = sb.get("saturation_flag", 0.0) >= 1.0
            overlap_ok = sb.get("doc_overlap_ratio", 0.0) >= self.overlap_min
            semantic_ok = sa_score >= self.min_semantic
            return saturated and overlap_ok and semantic_ok

        return apply_policy(trajectory_steps, policy)

    def sweep_thresholds(
        self,
        val_steps: list[dict[str, Any]],
        overlap_candidates: list[float] | None = None,
        semantic_candidates: list[float] | None = None,
    ) -> tuple[float, float]:
        """Grid search over (overlap_min, min_semantic) on validation data.

        Returns:
            Best (overlap_min, min_semantic) pair.
        """
        if overlap_candidates is None:
            overlap_candidates = [0.0, 0.25, 0.5, 0.67, 1.0]
        if semantic_candidates is None:
            semantic_candidates = [0.1, 0.2, 0.3, 0.4, 0.5]

        best = (0.5, 0.3)
        best_score = -1.0

        for ol in overlap_candidates:
            for ms in semantic_candidates:
                self.overlap_min = ol
                self.min_semantic = ms
                predictions = _collect_step_predictions(
                    val_steps,
                    lambda sd: (
                        sd.get("stream_b", {}).get("saturation_flag", 0.0) >= 1.0
                        and sd.get("stream_b", {}).get("doc_overlap_ratio", 0.0) >= ol
                        and sd.get("stream_a", {}).get("score", 0.0) >= ms
                    ),
                )
                score = _compute_f1_stop(predictions)
                if score > best_score:
                    best_score = score
                    best = (ol, ms)

        self.overlap_min, self.min_semantic = best
        return best


# ---------------------------------------------------------------------------
# Internal helpers for threshold sweeping
# ---------------------------------------------------------------------------
def _collect_step_predictions(
    flat_steps: list[dict[str, Any]],
    stop_fn: Callable[[dict[str, Any]], bool],
) -> list[dict[str, Any]]:
    """Group steps by question, apply early-stop logic, collect (pred, label) pairs."""
    # Group by question_id.
    from collections import defaultdict
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sd in flat_steps:
        groups[sd["question_id"]].append(sd)

    results = []
    for qid, steps in groups.items():
        steps_sorted = sorted(steps, key=lambda s: s["step"])
        chosen_step = steps_sorted[-1]
        for sd in steps_sorted:
            if stop_fn(sd):
                chosen_step = sd
                break
        results.append(
            {
                "question_id": qid,
                "stopping_step": chosen_step["step"],
                "evidence_sufficient": chosen_step.get("label", {}).get(
                    "evidence_sufficient", False
                ),
                "is_last_step": chosen_step["step"] == steps_sorted[-1]["step"],
            }
        )
    return results


def _compute_f1_stop(predictions: list[dict[str, Any]]) -> float:
    """F1 for correctly stopping when evidence is sufficient."""
    tp = fp = fn = 0
    for p in predictions:
        stopped = p["stopping_step"] < (
            max(x["stopping_step"] for x in predictions) if predictions else 0
        )
        # Actually we use: stopped early = not is_last_step
        stopped_early = not p["is_last_step"]
        sufficient = p["evidence_sufficient"]
        if stopped_early and sufficient:
            tp += 1
        elif stopped_early and not sufficient:
            fp += 1
        elif not stopped_early and sufficient:
            fn += 1

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def _compute_premature_rate(predictions: list[dict[str, Any]]) -> float:
    """Fraction of predictions where controller stopped but evidence was not sufficient."""
    n_premature = sum(
        1
        for p in predictions
        if not p["is_last_step"] and not p["evidence_sufficient"]
    )
    n_stopped = sum(1 for p in predictions if not p["is_last_step"])
    if n_stopped == 0:
        return 0.0
    # Lower premature rate is better → return negative for maximisation.
    return -n_premature / n_stopped
