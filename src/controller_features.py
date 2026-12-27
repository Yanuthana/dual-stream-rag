"""Selected Stream B features for the Step 7 stopping controller.

The extractor wraps the Step 6 incremental Stream B implementation so offline
replay and later live retrieval use the same feature definitions. Gold labels,
answers, supporting facts, future steps, and retrieval-condition names are
never used as inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.development_trajectories import resolve_path, sha256_file
from src.stream_b_features import LinguisticCache, find_forbidden_keys, original_bm25_scores
from src.stream_b_full_features import (
    STREAM_B_FULL_FEATURE_NAMES,
    FullStreamBFeatureExtractor,
    extract_trajectory_features,
    load_feasibility_config,
    runtime_view,
)

ROOT = Path(__file__).resolve().parents[1]

SELECTED_STREAM_B_FEATURES = [
    "entity_accum_unique_count",
    "n_unique_titles",
    "question_keyword_coverage",
    "bm25_mean_ratio_to_first",
]

ENTITY_FEATURES = [
    "entity_accum_unique_count",
    "n_unique_titles",
]

RELEVANCE_FEATURES = [
    "question_keyword_coverage",
    "bm25_mean_ratio_to_first",
]

PROTOTYPE_FEATURES = [
    "prototype_new_entity_count",
    "prototype_new_entity_ratio",
    "prototype_doc_overlap_ratio",
    "prototype_new_doc_count",
    "prototype_score_margin",
    "prototype_saturation_flag",
    "retrieval_step",
]

FORBIDDEN_CONTROLLER_INPUTS = {
    "answer",
    "gold_answer",
    "supporting_facts",
    "label",
    "labels",
    "label_stop",
    "label_continue",
    "evidence_sufficient",
    "coverage_ratio",
    "coverage_fraction",
    "first_sufficient_step",
    "question_id",
    "split",
    "condition",
    "question_type",
}


def load_step7_config(
    config_path: str | Path = "data/expanded/step7_controller_config.yaml",
) -> dict[str, Any]:
    path = resolve_path(config_path)
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_config_path"] = str(path)
    cfg["_config_sha256"] = sha256_file(path)
    return cfg


def load_step7_1_config(
    config_path: str | Path = "data/expanded/step7_1_controller_config.yaml",
) -> dict[str, Any]:
    return load_step7_config(config_path)


def assert_development_split(split: str) -> None:
    if split not in {"train", "validation"}:
        raise PermissionError(
            f"Step 7 controller work may use only train or validation, not {split}."
        )


def assert_not_sealed_path(path: Path) -> None:
    resolved = path.resolve()
    if "sealed" in resolved.parts or "fresh_test" in resolved.parts:
        raise PermissionError(f"Refusing to read sealed or fresh-test path {path}.")


def selected_feature_names(cfg: dict[str, Any] | None = None) -> list[str]:
    if cfg is None:
        return list(SELECTED_STREAM_B_FEATURES)
    return list(cfg.get("selected_stream_b_features") or SELECTED_STREAM_B_FEATURES)


def project_stream_b_features(
    full_features: dict[str, float],
    names: list[str] | None = None,
) -> dict[str, float]:
    names = names or SELECTED_STREAM_B_FEATURES
    missing = [name for name in names if name not in full_features]
    if missing:
        raise KeyError(f"Stream B feature payload is missing {missing}")
    projected = {}
    for name in names:
        value = float(full_features[name])
        if value != value or value in {float("inf"), float("-inf")}:
            raise ValueError(f"Non-finite Stream B feature {name}={value}")
        projected[name] = value
    return projected


def reject_forbidden_controller_inputs(payload: dict[str, Any]) -> None:
    forbidden = [key for key in payload if key in FORBIDDEN_CONTROLLER_INPUTS]
    if forbidden:
        raise ValueError(f"Controller inputs contain forbidden keys: {forbidden}")


class ControllerStreamBExtractor:
    """Incremental selected-feature extractor for offline replay and live use."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        cache: LinguisticCache | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        self.cfg = cfg or load_step7_config()
        self.feature_names = feature_names or selected_feature_names(self.cfg)
        feasibility_cfg = load_feasibility_config(
            "data/expanded/stream_b_feasibility_config.yaml"
        )
        model_name = feasibility_cfg.get("spacy", {}).get("model", "en_core_web_sm")
        self.inner = FullStreamBFeatureExtractor(
            feasibility_cfg,
            cache=cache or LinguisticCache(model_name),
        )

    def reset(self, question: str) -> None:
        self.inner.reset(question)

    def update(self, **kwargs: Any) -> dict[str, float]:
        full = self.inner.update(**kwargs)
        return project_stream_b_features(full, self.feature_names)

    def extract_runtime_steps(self, runtime: dict[str, Any]) -> list[dict[str, float]]:
        forbidden = find_forbidden_keys(runtime)
        if forbidden:
            raise ValueError(f"Runtime payload contains forbidden keys: {forbidden}")
        full_rows = self.inner.extract_runtime_steps(runtime)
        return [project_stream_b_features(row, self.feature_names) for row in full_rows]


def extract_selected_trajectory_features(
    trajectory: dict[str, Any],
    extractor: ControllerStreamBExtractor | None = None,
) -> list[dict[str, float]]:
    worker = extractor or ControllerStreamBExtractor()
    return worker.extract_runtime_steps(runtime_view(trajectory))


def extract_full_then_select(
    trajectory: dict[str, Any],
    names: list[str] | None = None,
) -> list[dict[str, float]]:
    full_rows = extract_trajectory_features(trajectory)
    return [project_stream_b_features(row, names) for row in full_rows]


__all__ = [
    "SELECTED_STREAM_B_FEATURES",
    "ENTITY_FEATURES",
    "RELEVANCE_FEATURES",
    "PROTOTYPE_FEATURES",
    "STREAM_B_FULL_FEATURE_NAMES",
    "ControllerStreamBExtractor",
    "assert_development_split",
    "assert_not_sealed_path",
    "extract_selected_trajectory_features",
    "load_step7_config",
    "original_bm25_scores",
    "project_stream_b_features",
    "reject_forbidden_controller_inputs",
    "selected_feature_names",
]
