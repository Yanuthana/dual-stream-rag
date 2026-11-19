"""run_experiments.py — Evaluate all stopping controllers on all conditions.

Usage:
    # Evaluate on all conditions (requires enriched trajectories for each)
    python scripts/run_experiments.py --config config.yaml

    # Evaluate one condition only
    python scripts/run_experiments.py --config config.yaml --condition normal

    # Quick debug run
    python scripts/run_experiments.py --config config.yaml --debug

This script:
1. Loads enriched trajectories for each condition.
2. Applies all four policies to the test split.
3. Saves per-condition and combined metrics to outputs/metrics/.
4. Generates all required plots to outputs/plots/.
5. Writes reports/poc_findings.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

from src.baselines import FixedBudgetBaseline, SemanticOnlyBaseline, HeuristicBaseline
from src.evaluate import evaluate_controller, build_comparison_table
from src.stopping_controller import DualStreamController
from src.trajectory_generator import load_trajectories
from src.robustness import CONDITIONS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--condition", default=None,
                   help="Single condition to evaluate. Default: all.")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def run_condition_eval(
    condition: str,
    cfg: dict,
    config_dir: Path,
    test_ids: set[str],
    val_trajectories: list[dict],
    val_ids: set[str],
    controller: DualStreamController | None,
    all_metrics: list[dict],
    n: int,
) -> None:
    """Evaluate all four policies for one retrieval condition."""
    enriched_path = (
        config_dir
        / cfg["output"]["trajectories_dir"]
        / condition
        / "trajectories_enriched.jsonl"
    )

    if not enriched_path.exists():
        print(f"WARNING: Enriched trajectories not found for condition '{condition}'.")
        print(f"  Expected: {enriched_path}")
        print(f"  Run: python scripts/train_controller.py --condition {condition}")
        return

    trajectories = load_trajectories(enriched_path)[:n]
    metrics_dir = config_dir / cfg["output"]["metrics_dir"]

    # --- Baseline A: Fixed Budget ---
    fb = FixedBudgetBaseline()
    m = evaluate_controller(
        trajectories, test_ids,
        policy_fn=fb.predict,
        controller_name="fixed_budget",
        output_dir=metrics_dir,
        condition=condition,
    )
    all_metrics.append(m)

    # --- Baseline B: Semantic-Only (threshold tuned on val set) ---
    sem = SemanticOnlyBaseline()
    if val_trajectories:
        flat_val = [
            dict(sd, question_id=t["question_id"])
            for t in val_trajectories
            for sd in t["steps"]
            if t["question_id"] in val_ids
        ]
        best_t = sem.sweep_threshold(flat_val)
        print(f"[{condition}] Semantic-Only threshold (val): {best_t:.3f}")
    m = evaluate_controller(
        trajectories, test_ids,
        policy_fn=sem.predict,
        controller_name="semantic_only",
        output_dir=metrics_dir,
        condition=condition,
    )
    all_metrics.append(m)

    # --- Baseline C: Heuristic ---
    heur = HeuristicBaseline()
    if val_trajectories:
        flat_val = [
            dict(sd, question_id=t["question_id"])
            for t in val_trajectories
            for sd in t["steps"]
            if t["question_id"] in val_ids
        ]
        best_ol, best_ms = heur.sweep_thresholds(flat_val)
        print(f"[{condition}] Heuristic thresholds (val): overlap={best_ol}, min_sem={best_ms}")
    m = evaluate_controller(
        trajectories, test_ids,
        policy_fn=heur.predict,
        controller_name="heuristic",
        output_dir=metrics_dir,
        condition=condition,
    )
    all_metrics.append(m)

    # --- Dual-Stream Controller ---
    if controller is not None:
        m = evaluate_controller(
            trajectories, test_ids,
            policy_fn=controller.predict_trajectory,
            controller_name="dual_stream",
            output_dir=metrics_dir,
            condition=condition,
        )
        all_metrics.append(m)
    else:
        print(f"WARNING: No trained dual-stream controller found.  Skipping for {condition}.")


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).parent.parent / config_path

    with config_path.open() as fh:
        cfg = yaml.safe_load(fh)

    mode = "debug" if args.debug else cfg.get("mode", "full")
    n = cfg["data"]["debug_n"] if mode == "debug" else cfg["data"]["full_n"]

    splits_path = config_path.parent / "data" / "splits.json"
    if not splits_path.exists():
        sys.exit("ERROR: Run scripts/prepare_data.py first.")

    with splits_path.open() as fh:
        splits = json.load(fh)
    test_ids = set(splits["test"])
    val_ids = set(splits["val"])

    # Load validation trajectories (for threshold selection).
    val_enriched_path = (
        config_path.parent
        / cfg["output"]["trajectories_dir"]
        / "normal"
        / "trajectories_enriched.jsonl"
    )
    val_trajectories = []
    if val_enriched_path.exists():
        all_enriched = load_trajectories(val_enriched_path)[:n]
        val_trajectories = [t for t in all_enriched if t["question_id"] in val_ids]

    # Load trained dual-stream controller.
    models_dir = config_path.parent / cfg["output"]["models_dir"]
    model_type = cfg["classifier"]["model"]
    controller_path = models_dir / f"controller_normal_{model_type}.json"
    controller = None
    if controller_path.exists():
        controller = DualStreamController.load(controller_path)
        print(f"Loaded controller from {controller_path} (threshold={controller.threshold:.3f})")
    else:
        print(f"WARNING: Trained controller not found at {controller_path}.")
        print("Run: python scripts/train_controller.py --condition normal")

    conditions_to_run = (
        ["normal", "distractor", "ranking_degraded"]
        if args.condition is None
        else [args.condition]
    )

    all_metrics: list[dict] = []

    for condition in conditions_to_run:
        print(f"\n{'#'*60}")
        print(f"# Evaluating condition: {condition}")
        print(f"# {CONDITIONS.get(condition, condition)}")
        print(f"{'#'*60}")
        run_condition_eval(
            condition, cfg, config_path.parent,
            test_ids, val_trajectories, val_ids,
            controller, all_metrics, n,
        )

    if not all_metrics:
        print("\nNo metrics were collected.  Check that enriched trajectories exist.")
        return

    # --- Save combined summary ---
    summary_rows = build_comparison_table(all_metrics)
    metrics_dir = config_path.parent / cfg["output"]["metrics_dir"]
    summary_path = metrics_dir / "summary.json"
    with summary_path.open("w") as fh:
        json.dump(summary_rows, fh, indent=2)
    print(f"\nSummary saved to {summary_path}")

    # Save as CSV.
    try:
        import pandas as pd
        df = pd.DataFrame(summary_rows)
        csv_path = metrics_dir / "summary.csv"
        df.to_csv(csv_path, index=False)
        print(f"Summary CSV saved to {csv_path}")
        print("\n" + df.to_string(index=False))
    except ImportError:
        print("pandas not available — CSV not written.")

    # --- Generate plots ---
    try:
        from scripts.visualise import generate_all_plots
        plots_dir = config_path.parent / cfg["output"]["plots_dir"]
        generate_all_plots(all_metrics, summary_rows, plots_dir, config_path.parent)
        print(f"\nPlots saved to {plots_dir}")
    except Exception as exc:
        print(f"WARNING: Plot generation failed: {exc}")

    # --- Generate report ---
    try:
        from scripts.write_report import write_findings_report
        reports_dir = config_path.parent / cfg["output"]["reports_dir"]
        write_findings_report(all_metrics, summary_rows, reports_dir, cfg)
        print(f"Report saved to {reports_dir}/poc_findings.md")
    except Exception as exc:
        print(f"WARNING: Report generation failed: {exc}")

    print("\nExperiment complete.")


if __name__ == "__main__":
    main()
