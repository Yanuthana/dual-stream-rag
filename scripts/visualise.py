"""visualise.py — Generate all required plots from actual experiment results.

All plots use real data from metrics dicts.  No values are hardcoded.
If data is missing or insufficient, the plot is skipped with a warning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CONTROLLER_LABELS = {
    "fixed_budget": "Fixed Budget",
    "semantic_only": "Semantic Only",
    "heuristic": "Heuristic",
    "dual_stream": "Dual-Stream\n(Proposed)",
}

CONDITION_LABELS = {
    "normal": "Normal",
    "distractor": "+Distractors",
    "ranking_degraded": "Ranking\nDegraded",
}

CONTROLLER_COLORS = {
    "fixed_budget": "#999999",
    "semantic_only": "#4477AA",
    "heuristic": "#EE6677",
    "dual_stream": "#228833",
}


def _get_color(name: str) -> str:
    for k, v in CONTROLLER_COLORS.items():
        if k in name:
            return v
    return "#888888"


def generate_all_plots(
    all_metrics: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    plots_dir: str | Path,
    project_dir: str | Path,
) -> None:
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not available.  Plots not generated.")
        return

    plot1_premature_stopping_bar(summary_rows, plots_dir, plt)
    plot2_avg_loops_bar(summary_rows, plots_dir, plt)
    plot3_robustness_heatmap(summary_rows, plots_dir, plt)
    plot4_trajectory_examples(all_metrics, project_dir, plots_dir, plt)


def plot1_premature_stopping_bar(
    rows: list[dict],
    plots_dir: Path,
    plt,
) -> None:
    """Bar chart: premature stopping rate by controller (Condition A only)."""
    normal = [r for r in rows if r.get("condition") == "normal"]
    if not normal:
        print("WARNING: No normal-condition data for plot 1.")
        return

    controllers = [r["controller"] for r in normal]
    rates = [r.get("premature_stop_rate") or 0.0 for r in normal]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [_get_color(c) for c in controllers]
    labels = [CONTROLLER_LABELS.get(c, c) for c in controllers]
    bars = ax.bar(labels, rates, color=colors, width=0.5, edgecolor="white")

    ax.bar_label(bars, fmt="{:.3f}", padding=3, fontsize=9)
    ax.set_ylabel("Premature Stopping Rate")
    ax.set_title("Premature Stopping Rate by Controller (Normal Condition)")
    ax.set_ylim(0, max(rates) * 1.35 + 0.05)
    ax.axhline(0, color="black", linewidth=0.8)
    fig.tight_layout()

    out = plots_dir / "plot1_premature_stopping.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Plot 1 saved: {out}")


def plot2_avg_loops_bar(
    rows: list[dict],
    plots_dir: Path,
    plt,
) -> None:
    """Bar chart: average retrieval loops by controller (Condition A only)."""
    normal = [r for r in rows if r.get("condition") == "normal"]
    if not normal:
        print("WARNING: No normal-condition data for plot 2.")
        return

    controllers = [r["controller"] for r in normal]
    loops = [r.get("avg_retrieval_loops") or 0.0 for r in normal]

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [_get_color(c) for c in controllers]
    labels = [CONTROLLER_LABELS.get(c, c) for c in controllers]
    bars = ax.bar(labels, loops, color=colors, width=0.5, edgecolor="white")

    ax.bar_label(bars, fmt="{:.2f}", padding=3, fontsize=9)
    ax.set_ylabel("Average Retrieval Loops")
    ax.set_title("Average Retrieval Loops by Controller (Normal Condition)")
    ax.set_ylim(0, max(loops) * 1.3 + 0.5)
    fig.tight_layout()

    out = plots_dir / "plot2_avg_loops.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Plot 2 saved: {out}")


def plot3_robustness_heatmap(
    rows: list[dict],
    plots_dir: Path,
    plt,
) -> None:
    """Heatmap: premature stopping rate — controller × condition."""
    import numpy as np

    controllers = list(dict.fromkeys(r["controller"] for r in rows))
    conditions = list(dict.fromkeys(r["condition"] for r in rows))

    if len(conditions) < 2:
        print("WARNING: Only one condition in data — robustness heatmap requires ≥ 2.")

    matrix = []
    for ctrl in controllers:
        row_data = []
        for cond in conditions:
            match = [
                r for r in rows
                if r["controller"] == ctrl and r["condition"] == cond
            ]
            val = match[0].get("premature_stop_rate") if match else None
            row_data.append(val if val is not None else float("nan"))
        matrix.append(row_data)

    data = np.array(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(max(6, len(conditions) * 2.5), max(4, len(controllers) * 1.5)))
    im = ax.imshow(data, aspect="auto", vmin=0, vmax=1, cmap="RdYlGn_r")
    fig.colorbar(im, ax=ax, label="Premature Stop Rate")

    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in conditions])
    ax.set_yticks(range(len(controllers)))
    ax.set_yticklabels([CONTROLLER_LABELS.get(c, c) for c in controllers])
    ax.set_title("Premature Stopping Rate: Controller × Retrieval Condition")

    for i in range(len(controllers)):
        for j in range(len(conditions)):
            val = data[i, j]
            if not (val != val):  # not nan
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9,
                        color="white" if val > 0.5 else "black")

    fig.tight_layout()
    out = plots_dir / "plot3_robustness_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Plot 3 saved: {out}")


def plot4_trajectory_examples(
    all_metrics: list[dict[str, Any]],
    project_dir: str | Path,
    plots_dir: Path,
    plt,
) -> None:
    """Three annotated trajectory traces (one figure per example).

    For each example, shows:
    - Stream A score per step.
    - New entity count per step.
    - Document overlap ratio per step.
    - Vertical line at the dual-stream controller's stopping step.
    - Shaded region after the earliest sufficient step.
    """
    project_dir = Path(project_dir)
    traj_path = project_dir / "outputs" / "trajectories" / "normal" / "trajectories_enriched.jsonl"
    if not traj_path.exists():
        print("WARNING: No enriched trajectories found for trajectory plot.")
        return

    # Load and pick interesting examples.
    import json as _json
    trajectories = []
    with traj_path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                trajectories.append(_json.loads(line))

    if not trajectories:
        return

    # Pick examples:
    # 1. One where dual-stream stops correctly.
    # 2. One premature stop.
    # 3. One where evidence never becomes sufficient.
    examples = _pick_examples(trajectories, all_metrics)

    for idx, (example_traj, label_str) in enumerate(examples[:3]):
        _plot_single_trajectory(example_traj, label_str, idx + 1, plots_dir, plt)


def _pick_examples(trajectories, all_metrics):
    """Select three illustrative trajectories."""
    # Find dual-stream per-question results.
    ds_results = {}
    for m in all_metrics:
        if m.get("controller") == "dual_stream" and m.get("condition") == "normal":
            for pq in m.get("per_question", []):
                ds_results[pq["question_id"]] = pq

    correct_stops = []
    premature_stops = []
    never_sufficient = []

    for traj in trajectories:
        qid = traj["question_id"]
        steps = traj["steps"]
        earliest = None
        for sd in steps:
            if sd.get("label", {}).get("evidence_sufficient", False):
                earliest = sd["step"]
                break

        pq = ds_results.get(qid, {})
        if earliest is None:
            never_sufficient.append((traj, "Evidence never sufficient in trajectory"))
        elif pq.get("is_premature_stop"):
            premature_stops.append((traj, f"Premature stop (earliest suff. step {earliest})"))
        elif pq.get("stopped_early") and pq.get("evidence_sufficient_at_stop"):
            correct_stops.append((traj, f"Correct stop at step {pq.get('stopping_step')}"))

    examples = []
    if correct_stops:
        examples.append(correct_stops[0])
    if premature_stops:
        examples.append(premature_stops[0])
    if never_sufficient:
        examples.append(never_sufficient[0])

    # Fill remaining slots with any available trajectory.
    remaining = [
        (t, "Example trajectory")
        for t in trajectories
        if t["question_id"] not in {e[0]["question_id"] for e in examples}
    ]
    while len(examples) < 3 and remaining:
        examples.append(remaining.pop(0))

    return examples


def _plot_single_trajectory(traj, label_str, example_num, plots_dir, plt):
    """Plot one annotated trajectory."""
    steps = traj["steps"]
    n_steps = len(steps)
    if n_steps == 0:
        return

    step_nums = [sd["step"] for sd in steps]
    stream_a = [sd.get("stream_a", {}).get("score", 0.0) for sd in steps]
    new_ents = [sd.get("stream_b", {}).get("new_entity_count", 0.0) for sd in steps]
    overlap = [sd.get("stream_b", {}).get("doc_overlap_ratio", 0.0) for sd in steps]
    saturation = [sd.get("stream_b", {}).get("saturation_flag", 0.0) for sd in steps]
    sufficient = [sd.get("label", {}).get("evidence_sufficient", False) for sd in steps]

    # Find earliest sufficient step.
    earliest = next((sd["step"] for sd in steps if sd.get("label", {}).get("evidence_sufficient", False)), None)

    fig, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True)

    # Panel 1: Stream A score.
    axes[0].plot(step_nums, stream_a, "o-", color="#228833", linewidth=2, label="Stream A score")
    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="0.5 reference")
    axes[0].set_ylabel("NLI Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].set_title(
        f"Trajectory Example {example_num}: {traj['question'][:60]}…\n({label_str})",
        fontsize=9,
    )

    # Panel 2: New entity count.
    axes[1].bar(step_nums, new_ents, color="#4477AA", alpha=0.75, label="New entities")
    axes[1].set_ylabel("New Entity Count")
    axes[1].legend(fontsize=8)

    # Panel 3: Document overlap.
    axes[2].plot(step_nums, overlap, "s-", color="#EE6677", linewidth=2, label="Doc overlap ratio")
    axes[2].set_ylabel("Overlap Ratio")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].set_xlabel("Retrieval Step")
    axes[2].legend(fontsize=8)

    # Shade region after earliest sufficient step.
    if earliest is not None:
        for ax in axes:
            ax.axvspan(earliest - 0.4, step_nums[-1] + 0.4, alpha=0.12, color="green",
                       label="Evidence sufficient" if ax == axes[0] else "")

    fig.tight_layout()
    out = plots_dir / f"plot4_trajectory_example_{example_num}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Trajectory plot {example_num} saved: {out}")
