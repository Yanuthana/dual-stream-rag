"""Train, persist, and run the Step 7 stopping controller.

The saved pipeline contains training-only imputation and scaling, the fitted
classifier, the ordered feature schema, and the validation-selected threshold.
Inference does not require labels, gold answers, or future retrieval results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.controller_features import reject_forbidden_controller_inputs

SCHEMA_VERSION = "controller_schema_v1"
MODEL_VERSION = "step7_logistic_v1"


class TrainingOnlyPreprocessor:
    """Median imputation and optional scaling fitted on training rows only."""

    def __init__(self, scale: bool = True) -> None:
        self.scale = scale
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler() if scale else None
        self.feature_names: list[str] = []
        self.fitted = False

    def fit(self, X: np.ndarray, feature_names: list[str]) -> "TrainingOnlyPreprocessor":
        self.feature_names = list(feature_names)
        imputed = self.imputer.fit_transform(X)
        if self.scaler is not None:
            self.scaler.fit(imputed)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor is not fitted.")
        imputed = self.imputer.transform(X)
        if self.scaler is not None:
            return self.scaler.transform(imputed)
        return imputed

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "scale": self.scale,
            "feature_names": self.feature_names,
            "imputer_statistics": self.imputer.statistics_.tolist(),
        }
        if self.scaler is not None:
            payload["scaler_mean"] = self.scaler.mean_.tolist()
            payload["scaler_scale"] = self.scaler.scale_.tolist()
        return payload


def _as_2d(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        return array.reshape(1, -1)
    return array


def train_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 2000,
    class_weight: str | None = "balanced",
    sample_weight: np.ndarray | None = None,
    random_state: int = 42,
) -> LogisticRegression:
    model = LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


def train_tree(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int = 3,
    min_samples_leaf: int = 20,
    class_weight: str | None = "balanced",
    sample_weight: np.ndarray | None = None,
    random_state: int = 42,
) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


def train_boosting(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int = 3,
    max_iter: int = 50,
    learning_rate: float = 0.10,
    min_samples_leaf: int = 50,
    class_weight: str | None = "balanced",
    sample_weight: np.ndarray | None = None,
    random_state: int = 42,
) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_depth=max_depth,
        max_iter=max_iter,
        learning_rate=learning_rate,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=random_state,
    )
    model.fit(X, y, sample_weight=sample_weight)
    return model


def stop_probabilities(model: Any, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(_as_2d(X))
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(proba), dtype=float)
    return proba[:, classes.index(1)]


class FittedController:
    """Loadable STOP/CONTINUE controller for offline replay and live retrieval."""

    def __init__(
        self,
        *,
        model: Any,
        preprocessor: TrainingOnlyPreprocessor,
        feature_names: list[str],
        threshold: float,
        model_type: str,
        config_id: str,
        stream_b_features: list[str],
        uses_jev: bool,
        uses_step: bool,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.preprocessor = preprocessor
        self.feature_names = list(feature_names)
        self.threshold = float(threshold)
        self.model_type = model_type
        self.config_id = config_id
        self.stream_b_features = list(stream_b_features)
        self.uses_jev = uses_jev
        self.uses_step = uses_step
        self.metadata = metadata or {}

    def vector_from_inputs(
        self,
        jev_score: float | None,
        stream_b_features: dict[str, float] | None,
        retrieval_step: float | int | None,
    ) -> np.ndarray:
        stream_b_features = dict(stream_b_features or {})
        reject_forbidden_controller_inputs(stream_b_features)
        values = []
        for name in self.feature_names:
            if name == "jev_score":
                if jev_score is None:
                    raise ValueError("jev_score is required by this controller.")
                values.append(float(jev_score))
            elif name == "retrieval_step":
                if retrieval_step is None:
                    if "retrieval_step" in stream_b_features:
                        values.append(float(stream_b_features["retrieval_step"]))
                    else:
                        raise ValueError("retrieval_step is required by this controller.")
                else:
                    values.append(float(retrieval_step))
            else:
                if name not in stream_b_features:
                    raise KeyError(f"Missing Stream B feature: {name}")
                values.append(float(stream_b_features[name]))
        return np.asarray(values, dtype=float).reshape(1, -1)

    def predict_stop(
        self,
        jev_score: float | None,
        stream_b_features: dict[str, float] | None = None,
        retrieval_step: float | int | None = None,
    ) -> dict[str, Any]:
        raw = self.vector_from_inputs(jev_score, stream_b_features, retrieval_step)
        transformed = self.preprocessor.transform(raw)
        probability = float(stop_probabilities(self.model, transformed)[0])
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError(f"STOP probability out of range: {probability}")
        decision = "STOP" if probability >= self.threshold else "CONTINUE"
        diagnostics = {
            name: float(raw[0, index]) for index, name in enumerate(self.feature_names)
        }
        return {
            "stop_probability": probability,
            "decision": decision,
            "threshold": self.threshold,
            "feature_values": diagnostics,
            "model_type": self.model_type,
            "config_id": self.config_id,
        }

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        transformed = self.preprocessor.transform(_as_2d(X))
        return stop_probabilities(self.model, transformed)

    def coefficients(self) -> dict[str, float] | None:
        if not hasattr(self.model, "coef_"):
            return None
        return {
            name: float(coef)
            for name, coef in zip(self.feature_names, self.model.coef_[0])
        }

    def save(self, directory: str | Path) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, directory / "model.joblib")
        joblib.dump(self.preprocessor, directory / "preprocessor.joblib")
        schema = {
            "schema_version": SCHEMA_VERSION,
            "model_version": MODEL_VERSION,
            "config_id": self.config_id,
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "stream_b_features": self.stream_b_features,
            "uses_jev": self.uses_jev,
            "uses_step": self.uses_step,
            "threshold": self.threshold,
            "preprocessor": self.preprocessor.to_dict(),
            "coefficients": self.coefficients(),
            "metadata": self.metadata,
        }
        (directory / "schema.json").write_text(
            json.dumps(schema, indent=2) + "\n", encoding="utf-8"
        )
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "FittedController":
        directory = Path(directory)
        schema = json.loads((directory / "schema.json").read_text(encoding="utf-8"))
        model = joblib.load(directory / "model.joblib")
        preprocessor = joblib.load(directory / "preprocessor.joblib")
        return cls(
            model=model,
            preprocessor=preprocessor,
            feature_names=schema["feature_names"],
            threshold=schema["threshold"],
            model_type=schema["model_type"],
            config_id=schema["config_id"],
            stream_b_features=schema.get("stream_b_features") or [],
            uses_jev=bool(schema.get("uses_jev")),
            uses_step=bool(schema.get("uses_step")),
            metadata=schema.get("metadata") or {},
        )


def fit_controller(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    *,
    model_type: str = "logistic_regression",
    scale: bool = True,
    C: float = 1.0,
    max_iter: int = 2000,
    class_weight: str | None = "balanced",
    sample_weight: np.ndarray | None = None,
    random_state: int = 42,
    tree_max_depth: int = 3,
    tree_min_samples_leaf: int = 20,
    threshold: float = 0.5,
    config_id: str = "unnamed",
    stream_b_features: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> FittedController:
    preprocessor = TrainingOnlyPreprocessor(scale=scale and model_type == "logistic_regression")
    preprocessor.fit(X_train, feature_names)
    X_fit = preprocessor.transform(X_train)
    if model_type == "decision_tree":
        model = train_tree(
            X_fit,
            y_train,
            max_depth=tree_max_depth,
            min_samples_leaf=tree_min_samples_leaf,
            class_weight=class_weight,
            sample_weight=sample_weight,
            random_state=random_state,
        )
    elif model_type == "gradient_boosting":
        model = train_boosting(
            X_fit,
            y_train,
            class_weight=class_weight,
            sample_weight=sample_weight,
            random_state=random_state,
        )
    else:
        model = train_logistic(
            X_fit,
            y_train,
            C=C,
            max_iter=max_iter,
            class_weight=class_weight,
            sample_weight=sample_weight,
            random_state=random_state,
        )
    stream_b = stream_b_features or [
        name for name in feature_names if name not in {"jev_score", "retrieval_step"}
    ]
    return FittedController(
        model=model,
        preprocessor=preprocessor,
        feature_names=feature_names,
        threshold=threshold,
        model_type=model_type,
        config_id=config_id,
        stream_b_features=stream_b,
        uses_jev="jev_score" in feature_names,
        uses_step="retrieval_step" in feature_names,
        metadata=metadata,
    )


class RawScoreController:
    """Threshold a raw score such as JEV without a learned classifier."""

    def __init__(self, threshold: float, score_name: str = "jev_score") -> None:
        self.threshold = float(threshold)
        self.score_name = score_name
        self.feature_names = [score_name]
        self.model_type = "raw_threshold"
        self.config_id = "raw_jev_threshold"

    def predict_stop(
        self,
        jev_score: float | None,
        stream_b_features: dict[str, float] | None = None,
        retrieval_step: float | int | None = None,
    ) -> dict[str, Any]:
        if jev_score is None:
            raise ValueError("jev_score is required.")
        probability = float(jev_score)
        decision = "STOP" if probability >= self.threshold else "CONTINUE"
        return {
            "stop_probability": probability,
            "decision": decision,
            "threshold": self.threshold,
            "feature_values": {"jev_score": probability},
            "model_type": self.model_type,
            "config_id": self.config_id,
        }


def predict_stop(
    jev_score: float,
    stream_b_features: dict[str, float] | None = None,
    retrieval_step: float | int | None = None,
    model_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Inference entry point for later live retrieval.

    The function loads the saved development controller. It does not read
    supporting-fact labels, gold answers, future retrieval results, or the
    sealed test split.
    """
    directory = Path(model_dir) if model_dir is not None else (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "expanded"
        / "step7_controller"
        / "models"
        / "selected_development"
    )
    schema_path = directory / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if schema.get("model_type") == "raw_threshold":
        controller = RawScoreController(float(schema["threshold"]))
        return controller.predict_stop(jev_score, stream_b_features, retrieval_step)
    controller = FittedController.load(directory)
    return controller.predict_stop(jev_score, stream_b_features, retrieval_step)
