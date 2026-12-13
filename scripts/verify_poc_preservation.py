"""Read-only check that the saved 100-question PoC still matches its records.

This script loads the saved controller and trajectories and compares decisions
with outputs/metrics. It does not train, download models, or write result files.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluate import collect_results, compute_metrics  # noqa: E402
from src.stopping_controller import DualStreamController  # noqa: E402
from src.trajectory_generator import load_trajectories  # noqa: E402

GOLD_SHA = "3fcdb4fbc9487aadf8b5ca5619221e2420e489c63f60b03f02c430689b176da2"
SPLITS_SHA = "fa43d7d59140c62d2d16f8b16f9da86d6c9f5e2a4bddc6e6f000fa4cb1ef47cd"
TRAJECTORY_SHA = {
    "normal": "19fef9117083483dd8687b1e9e24e7fc3497b272b2ed64829510746b76e39372",
    "distractor": "846b9b16194fa7f666375f0b646fa7715cb766bef78ae1083bc718be427a41f7",
    "ranking_degraded": "eba8c90de8dbe47e450e0cc1d77f87e26fdada5d2e0c976b4584c76175ffed09",
}

REQUIRED = [
    "config_poc100.yaml",
    "config.yaml",
    "data/hotpot_n100_seed42.gold.json",
    "data/splits_n100_seed42.json",
    "data/splits.json",
    "outputs/models/controller_normal_logistic_regression.json",
    "outputs/models/training_meta_normal_logistic_regression.json",
    "outputs/metrics/summary.csv",
    "outputs/metrics/summary.json",
    "reports/poc_findings.md",
    "reports/poc_diagnostic_analysis.md",
    "experiments/stream_a_comparison/comparison_metrics.json",
    "experiments/stream_a_comparison/experiment_config.json",
    "experiments/stream_a_comparison/dataset_manifest.json",
    "experiments/stream_a_nano_jev/comparison_metrics.json",
    "experiments/stream_a_nano_jev/experiment_config.json",
    "experiments/stream_a_nano_jev/stream_a_nano_jev_report.md",
    "experiments/stream_a_nano_jev/contamination_audit.json",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(errors: list[str], message: str) -> None:
    errors.append(message)
    print(f"FAIL  {message}")


def ok(message: str) -> None:
    print(f"OK    {message}")


def check_files(errors: list[str]) -> None:
    for relative in REQUIRED:
        path = ROOT / relative
        if path.is_file():
            ok(relative)
        else:
            fail(errors, f"missing {relative}")
    for condition in TRAJECTORY_SHA:
        relative = f"outputs/trajectories/{condition}/trajectories_enriched.jsonl"
        path = ROOT / relative
        if path.is_file():
            ok(relative)
        else:
            fail(errors, f"missing {relative}")


def check_hashes(errors: list[str]) -> None:
    checks = {
        "data/hotpot_n100_seed42.gold.json": GOLD_SHA,
        "data/splits_n100_seed42.json": SPLITS_SHA,
    }
    for condition, digest in TRAJECTORY_SHA.items():
        checks[f"outputs/trajectories/{condition}/trajectories.jsonl"] = digest
    for relative, expected in checks.items():
        path = ROOT / relative
        if not path.is_file():
            fail(errors, f"cannot hash missing {relative}")
            continue
        actual = sha256(path)
        if actual == expected:
            ok(f"sha256 {relative}")
        else:
            fail(errors, f"sha256 mismatch {relative}: {actual}")


def check_split_identity(errors: list[str]) -> None:
    frozen = json.loads((ROOT / "data/splits_n100_seed42.json").read_text())
    recorded = json.loads(
        (ROOT / "experiments/stream_a_comparison/experiment_config.json").read_text()
    )["question_ids_by_split"]
    for name in ("train", "val", "test"):
        if frozen.get(name) == recorded.get(name):
            ok(f"original {name} ids match the Stream A manifest ({len(frozen[name])})")
        else:
            fail(errors, f"original {name} ids differ from the Stream A manifest")
    active = json.loads((ROOT / "data/splits.json").read_text())
    active_sizes = {name: len(active.get(name, [])) for name in ("train", "val", "test")}
    if active_sizes == {"train": 100, "val": 40, "test": 60} and active != frozen:
        print(
            "NOTE  data/splits.json is the later 100/40/60 prototype. "
            "Saved metrics use data/splits_n100_seed42.json."
        )
    elif active == frozen:
        ok("data/splits.json matches the original 60/20/20 split")
    else:
        fail(errors, f"data/splits.json has unexpected sizes {active_sizes}")


def replay_controller(errors: list[str]) -> None:
    controller_path = ROOT / "outputs/models/controller_normal_logistic_regression.json"
    if not controller_path.is_file():
        fail(errors, "controller file missing; replay skipped")
        return
    controller = DualStreamController.load(controller_path)
    if controller.threshold != 0.35:
        fail(errors, f"controller threshold is {controller.threshold}, expected 0.35")
    else:
        ok("controller threshold 0.35")

    splits = json.loads((ROOT / "data/splits_n100_seed42.json").read_text())
    test_ids = set(splits["test"])
    for condition in ("normal", "distractor", "ranking_degraded"):
        enriched_path = (
            ROOT / "outputs/trajectories" / condition / "trajectories_enriched.jsonl"
        )
        saved_path = ROOT / "outputs/metrics" / f"{condition}_dual_stream.json"
        if not enriched_path.is_file() or not saved_path.is_file():
            fail(errors, f"replay inputs missing for {condition}")
            continue
        trajectories = load_trajectories(enriched_path)
        replayed = collect_results(
            trajectories,
            test_ids,
            controller.predict_trajectory,
            "dual_stream",
        )
        saved = json.loads(saved_path.read_text())
        saved_by_id = {row["question_id"]: row for row in saved["per_question"]}
        mismatches = []
        for row in replayed:
            saved_row = saved_by_id.get(row["question_id"])
            if saved_row is None:
                mismatches.append(row["question_id"])
                continue
            if (
                row["stopping_step"] != saved_row["stopping_step"]
                or row["is_premature_stop"] != saved_row["is_premature_stop"]
            ):
                mismatches.append(row["question_id"])
        metrics = compute_metrics(replayed)
        saved_rate = saved["aggregate"]["premature_stops"]["rate"]
        if mismatches or metrics["premature_stops"]["rate"] != saved_rate:
            fail(
                errors,
                f"{condition} replay differs on {len(mismatches)} questions "
                f"(replay rate {metrics['premature_stops']['rate']}, "
                f"saved rate {saved_rate})",
            )
        else:
            ok(
                f"{condition} dual_stream replay matches "
                f"{len(replayed)} saved test questions"
            )


def main() -> None:
    errors: list[str] = []
    check_files(errors)
    if not errors:
        check_hashes(errors)
        check_split_identity(errors)
        replay_controller(errors)
    print()
    if errors:
        print(f"{len(errors)} check(s) failed.")
        sys.exit(1)
    print("Saved 100-question results match the recorded controller and splits.")
    print("No result file was written.")


if __name__ == "__main__":
    main()
