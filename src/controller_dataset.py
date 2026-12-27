"""Build leakage-safe controller training tables from Step 6 development artifacts.

Labels come from supporting-fact coverage and are stored separately from
controller input features. The sealed fresh-test split is never opened.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.controller_features import (
    FORBIDDEN_CONTROLLER_INPUTS,
    assert_development_split,
    assert_not_sealed_path,
    load_step7_config,
)
from src.development_trajectories import load_jsonl, load_split_ids, resolve_path
from src.stream_b_full_features import STREAM_B_FULL_FEATURE_NAMES

LABEL_COLUMNS = {
    "label_stop",
    "label_continue",
    "evidence_sufficient",
    "coverage_ratio",
    "question_type",
}

METADATA_COLUMNS = {
    "question_id",
    "split",
    "condition",
    "step",
}


def feature_table_path(cfg: dict[str, Any], split: str) -> Path:
    assert_development_split(split)
    path = resolve_path(cfg["feature_root"]) / f"{split}_features.jsonl"
    assert_not_sealed_path(path)
    return path


def load_feature_frame(cfg: dict[str, Any], split: str) -> pd.DataFrame:
    path = feature_table_path(cfg, split)
    rows = []
    for row in load_jsonl(path):
        if row.get("split") != split:
            raise RuntimeError(f"Feature row split mismatch in {path}: {row.get('split')}")
        payload = {
            "question_id": row["question_id"],
            "split": row["split"],
            "condition": row["condition"],
            "step": int(row["step"]),
            "jev_score": row.get("jev_score"),
            "label_stop": int(row["label_stop"]),
            "evidence_sufficient": bool(row["evidence_sufficient"]),
            "coverage_ratio": float(row["coverage_ratio"]),
            "question_type": row.get("question_type"),
        }
        stream_b = row.get("stream_b") or {}
        leaked = [key for key in stream_b if key in FORBIDDEN_CONTROLLER_INPUTS]
        if leaked:
            raise RuntimeError(f"Stream B payload contains label or identity keys: {leaked}")
        payload.update(stream_b)
        rows.append(payload)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No feature rows in {path}")
    return frame


def load_development_tables(cfg: dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    cfg = cfg or load_step7_config()
    sealed = resolve_path(cfg["sealed_fresh_test"])
    if "sealed" not in sealed.parts:
        raise RuntimeError("Fresh-test path is not sealed.")
    split_ids = load_split_ids(resolve_path(cfg["split_manifest"]))
    train_ids = set(split_ids["train"])
    val_ids = set(split_ids["validation"])
    test_ids = set(split_ids["test"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise RuntimeError("Question-level split overlap detected.")
    tables = {
        "train": load_feature_frame(cfg, "train"),
        "validation": load_feature_frame(cfg, "validation"),
    }
    for split, frame in tables.items():
        expected = train_ids if split == "train" else val_ids
        found = set(frame["question_id"])
        if found != expected:
            raise RuntimeError(
                f"{split} feature questions do not match the split manifest. "
                f"missing={len(expected - found)} extra={len(found - expected)}"
            )
        if found & test_ids:
            raise RuntimeError(f"{split} features overlap sealed test question IDs.")
        expected_n = int(cfg["expected_questions"][split])
        if len(found) != expected_n:
            raise RuntimeError(f"{split} has {len(found)} questions, expected {expected_n}.")
    return tables


def verify_label_alignment(cfg: dict[str, Any], tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    mismatches = 0
    checked = 0
    missing_label_files = []
    for split, frame in tables.items():
        for condition in cfg["conditions"]:
            label_path = (
                resolve_path(cfg["trajectory_root"]) / split / condition / "labels.jsonl"
            )
            assert_not_sealed_path(label_path)
            if not label_path.exists():
                missing_label_files.append(str(label_path))
                continue
            labels = {row["question_id"]: row for row in load_jsonl(label_path)}
            subset = frame[frame["condition"] == condition]
            for question_id, group in subset.groupby("question_id", sort=False):
                record = labels.get(question_id)
                if record is None:
                    mismatches += 1
                    continue
                by_step = {int(item["step"]): item for item in record["step_labels"]}
                for _, row in group.iterrows():
                    checked += 1
                    label = by_step.get(int(row["step"]))
                    if label is None:
                        mismatches += 1
                        continue
                    expected = 1 if label["evidence_sufficient"] else 0
                    if int(row["label_stop"]) != expected:
                        mismatches += 1
                    if bool(row["evidence_sufficient"]) != bool(label["evidence_sufficient"]):
                        mismatches += 1
    if missing_label_files:
        raise RuntimeError(f"Missing label files: {missing_label_files}")
    if mismatches:
        raise RuntimeError(f"Feature-table labels disagree with labels.jsonl: {mismatches}")
    return {"checked_states": checked, "mismatches": 0}


def missing_invalid_report(frame: pd.DataFrame, feature_names: Iterable[str]) -> dict[str, Any]:
    report = {}
    n = len(frame)
    for name in feature_names:
        values = pd.to_numeric(frame[name], errors="coerce")
        missing = int(values.isna().sum())
        finite = values[np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))]
        invalid = int((~np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))).sum()) - missing
        report[name] = {
            "missing": missing,
            "invalid": max(invalid, 0),
            "missing_or_invalid": int((~np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))).sum()),
            "n": n,
        }
    return report


def dataset_summary(frame: pd.DataFrame, split: str) -> dict[str, Any]:
    n_questions = int(frame["question_id"].nunique())
    n_states = int(len(frame))
    n_stop = int((frame["label_stop"] == 1).sum())
    n_continue = int((frame["label_stop"] == 0).sum())
    by_condition = {}
    for condition, group in frame.groupby("condition"):
        by_condition[str(condition)] = {
            "n_questions": int(group["question_id"].nunique()),
            "n_trajectories": int(group.groupby(["question_id", "condition"]).ngroups),
            "n_states": int(len(group)),
            "n_stop": int((group["label_stop"] == 1).sum()),
            "n_continue": int((group["label_stop"] == 0).sum()),
            "stop_rate": float((group["label_stop"] == 1).mean()),
        }
    by_step = {}
    for step, group in frame.groupby("step"):
        by_step[str(int(step))] = {
            "n_states": int(len(group)),
            "n_stop": int((group["label_stop"] == 1).sum()),
            "n_continue": int((group["label_stop"] == 0).sum()),
            "stop_rate": float((group["label_stop"] == 1).mean()),
        }
    lengths = (
        frame.groupby(["question_id", "condition"]).size().rename("n_steps").reset_index()
    )
    length_counts = {
        str(int(length)): int(count)
        for length, count in lengths["n_steps"].value_counts().sort_index().items()
    }
    never_sufficient = 0
    first_sufficient = []
    for (_, _), group in frame.groupby(["question_id", "condition"], sort=False):
        ordered = group.sort_values("step")
        sufficient_steps = ordered.loc[ordered["evidence_sufficient"], "step"]
        if sufficient_steps.empty:
            never_sufficient += 1
        else:
            first_sufficient.append(int(sufficient_steps.iloc[0]))
    question_state_counts = frame.groupby("question_id").size()
    return {
        "split": split,
        "n_questions": n_questions,
        "n_trajectories": int(frame.groupby(["question_id", "condition"]).ngroups),
        "n_states": n_states,
        "n_stop": n_stop,
        "n_continue": n_continue,
        "stop_rate": float(n_stop / n_states) if n_states else 0.0,
        "by_condition": by_condition,
        "by_step": by_step,
        "trajectory_length_counts": length_counts,
        "never_sufficient_trajectories": never_sufficient,
        "mean_first_sufficient_step": (
            float(np.mean(first_sufficient)) if first_sufficient else None
        ),
        "question_state_count": {
            "min": int(question_state_counts.min()),
            "max": int(question_state_counts.max()),
            "mean": float(question_state_counts.mean()),
            "median": float(question_state_counts.median()),
        },
        "note": (
            "Each question contributes states from all retrieval conditions. "
            "Longer trajectories produce more state rows; training uses "
            "question-equal sample weights so those questions do not dominate."
        ),
    }


def nested_question_subsets(
    question_ids: list[str],
    sizes: list[int],
    seed: int,
) -> dict[int, list[str]]:
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Training question IDs must be unique.")
    rng = np.random.RandomState(seed)
    order = list(question_ids)
    rng.shuffle(order)
    subsets = {}
    previous: list[str] = []
    for size in sizes:
        if size > len(order):
            raise ValueError(f"Requested subset size {size} exceeds {len(order)} questions.")
        chosen = order[:size]
        if previous and chosen[: len(previous)] != previous:
            raise RuntimeError("Nested subset construction failed.")
        subsets[size] = chosen
        previous = chosen
    return subsets


def subset_frame(frame: pd.DataFrame, question_ids: Iterable[str]) -> pd.DataFrame:
    wanted = set(question_ids)
    subset = frame[frame["question_id"].isin(wanted)].copy()
    found = set(subset["question_id"])
    if found != wanted:
        raise RuntimeError(
            f"Subset is missing questions: {sorted(wanted - found)[:5]}"
        )
    return subset


def controller_input_columns(feature_names: list[str]) -> list[str]:
    leaked = [name for name in feature_names if name in LABEL_COLUMNS or name in METADATA_COLUMNS]
    if leaked:
        raise ValueError(f"Controller feature list contains non-input columns: {leaked}")
    return list(feature_names)


def matrix_from_frame(frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    names = controller_input_columns(feature_names)
    values = frame[names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    return values


def labels_from_frame(frame: pd.DataFrame) -> np.ndarray:
    return frame["label_stop"].to_numpy(dtype=int)


def question_equal_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("question_id")["question_id"].transform("size").to_numpy(dtype=float)
    weights = 1.0 / counts
    return weights


def trajectory_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records = []
    grouped = frame.sort_values(["question_id", "condition", "step"]).groupby(
        ["question_id", "condition"], sort=False
    )
    for (question_id, condition), group in grouped:
        steps = []
        first_sufficient = None
        for _, row in group.iterrows():
            sufficient = bool(row["evidence_sufficient"])
            step = int(row["step"])
            if sufficient and first_sufficient is None:
                first_sufficient = step
            steps.append(
                {
                    "step": step,
                    "evidence_sufficient": sufficient,
                    "coverage_ratio": float(row["coverage_ratio"]),
                    "jev_score": float(row["jev_score"]),
                    "row_index": int(row.name) if isinstance(row.name, (int, np.integer)) else None,
                }
            )
        records.append(
            {
                "question_id": question_id,
                "condition": condition,
                "steps": steps,
                "n_steps": len(steps),
                "first_sufficient_step": first_sufficient,
                "never_sufficient": first_sufficient is None,
                "indices": group.index.to_numpy(),
            }
        )
    return records


def inspect_feature_quality(frame: pd.DataFrame) -> dict[str, Any]:
    names = ["jev_score", *STREAM_B_FULL_FEATURE_NAMES]
    present = [name for name in names if name in frame.columns]
    return missing_invalid_report(frame, present)


def class_balance_by_question_length(frame: pd.DataFrame) -> dict[str, Any]:
    lengths = frame.groupby(["question_id", "condition"]).size()
    merged = frame.merge(
        lengths.rename("traj_len"),
        left_on=["question_id", "condition"],
        right_index=True,
    )
    summary = {}
    for length, group in merged.groupby("traj_len"):
        summary[str(int(length))] = {
            "n_states": int(len(group)),
            "stop_rate": float(group["label_stop"].mean()),
        }
    return summary
