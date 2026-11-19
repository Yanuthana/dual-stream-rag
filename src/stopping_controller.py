"""stopping_controller.py — Dual-Stream STOP/CONTINUE decision controller.

ARCHITECTURE
------------
At each retrieval step the controller receives:
  - stream_a_score: semantic sufficiency estimate from Stream A.
  - stream_b_features: trajectory dynamics features from Stream B.

It produces a binary decision: STOP (1) or CONTINUE (0).

The controller uses a trained scikit-learn classifier (default: Logistic
Regression) on the combined feature vector:
  [stream_a_score, new_entity_count, new_entity_ratio,
   doc_overlap_ratio, new_doc_count, score_margin, saturation_flag, step]

MODULARITY NOTE
---------------
Stream A can be replaced by passing a custom verifier function.  This allows
HALT's original verifier outputs to be used as Stream A in a future
experiment without changing the controller code.

INTEGRITY RULE
--------------
The classifier must be trained on training-split data only.  The decision
threshold must be selected on validation-split data.  Both must be applied
unmodified to the test split.  Gold supporting facts must NEVER be features.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.trajectory_features import FEATURE_NAMES, build_feature_vector


class DualStreamController:
    """Combine Stream A and Stream B scores to make STOP/CONTINUE decisions.

    Args:
        classifier: A fitted scikit-learn classifier with a predict_proba method.
        threshold: Probability threshold for the STOP class.  Chosen on val set.
        feature_names: Ordered list of feature names (must match FEATURE_NAMES).
    """

    name = "dual_stream"

    def __init__(
        self,
        classifier=None,
        threshold: float = 0.5,
        feature_names: list[str] | None = None,
    ) -> None:
        self.classifier = classifier
        self.threshold = threshold
        self.feature_names = feature_names or FEATURE_NAMES
        self._is_fitted = classifier is not None

    def predict_step(
        self,
        stream_a_score: float,
        stream_b_features: dict[str, float],
    ) -> dict[str, Any]:
        """Make a stop/continue decision for a single retrieval step.

        Args:
            stream_a_score: Output of SemanticVerifier.score()["score"].
            stream_b_features: Output of extract_step_features().

        Returns:
            {
              "decision": "STOP" | "CONTINUE",
              "stop_probability": float,
              "feature_vector": list[float],
            }
        """
        if not self._is_fitted:
            raise RuntimeError(
                "Controller is not fitted.  Call train() or load() first."
            )

        fv = build_feature_vector(stream_a_score, stream_b_features)
        X = np.array([fv])

        proba = self.classifier.predict_proba(X)[0]
        # Class index: 0 = CONTINUE, 1 = STOP.
        stop_idx = list(self.classifier.classes_).index(1)
        stop_prob = float(proba[stop_idx])

        decision = "STOP" if stop_prob >= self.threshold else "CONTINUE"

        return {
            "decision": decision,
            "stop_probability": stop_prob,
            "feature_vector": fv,
        }

    def predict_trajectory(
        self,
        trajectory_steps: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply the controller to a full trajectory (offline replay).

        The controller evaluates each step in order.  Once it returns STOP,
        subsequent steps are not processed (but they remain in the saved
        trajectory for analysis purposes).

        Args:
            trajectory_steps: Steps with "stream_a" and "stream_b" pre-attached.

        Returns:
            {
              "stopping_step": int,
              "n_loops": int,
              "stopped_early": bool,
              "stopping_evidence": str,
              "stopping_label": dict,
              "step_decisions": list[dict],
            }
        """
        last_step = trajectory_steps[-1]
        chosen = last_step
        step_decisions = []

        for step_dict in trajectory_steps:
            sa_score = step_dict.get("stream_a", {}).get("score", 0.5)
            sb_features = step_dict.get("stream_b", {})
            decision_result = self.predict_step(sa_score, sb_features)
            step_decisions.append(
                {
                    "step": step_dict["step"],
                    "decision": decision_result["decision"],
                    "stop_probability": decision_result["stop_probability"],
                }
            )
            if decision_result["decision"] == "STOP":
                chosen = step_dict
                break

        return {
            "stopping_step": chosen["step"],
            "n_loops": chosen["step"] + 1,
            "stopped_early": chosen["step"] < last_step["step"],
            "stopping_evidence": chosen["accumulated_evidence"],
            "stopping_label": chosen.get("label", {}),
            "step_decisions": step_decisions,
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save the fitted classifier and threshold to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "threshold": self.threshold,
            "feature_names": self.feature_names,
            "classifier_pickle": pickle.dumps(self.classifier).hex(),
        }
        with path.open("w") as fh:
            json.dump(payload, fh)
        print(f"Controller saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> "DualStreamController":
        """Load a previously saved controller from disk."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Controller file not found: {path}")
        with path.open() as fh:
            payload = json.load(fh)
        clf = pickle.loads(bytes.fromhex(payload["classifier_pickle"]))
        return cls(
            classifier=clf,
            threshold=payload["threshold"],
            feature_names=payload.get("feature_names", FEATURE_NAMES),
        )
