"""generate_trajectories.py — Generate and cache retrieval trajectories for all conditions.

Usage:
    # Normal condition (required first)
    python scripts/generate_trajectories.py --config config.yaml --condition normal

    # Distractor condition
    python scripts/generate_trajectories.py --config config.yaml --condition distractor

    # Ranking degradation condition
    python scripts/generate_trajectories.py --config config.yaml --condition ranking_degraded

    # All conditions
    python scripts/generate_trajectories.py --config config.yaml --all

    # Force regenerate even if cached
    python scripts/generate_trajectories.py --config config.yaml --all --force

After generation, trajectories are saved to:
  outputs/trajectories/{condition}/trajectories.jsonl

These plain JSONL files do NOT include Stream A or Stream B features yet.
Run scripts/train_controller.py to enrich them and train the classifier.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml

from src.data_loader import load_gold_json, load_splits, filter_by_split
from src.robustness import sample_distractors, perturb_ranking
from src.trajectory_generator import generate_and_save_trajectories


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument(
        "--condition",
        choices=["normal", "distractor", "ranking_degraded"],
        default="normal",
    )
    p.add_argument("--all", action="store_true", help="Generate all three conditions.")
    p.add_argument("--force", action="store_true", help="Overwrite existing trajectories.")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def run_condition(
    condition: str,
    records,
    cfg: dict,
    config_dir: Path,
    force: bool,
) -> None:
    traj_dir = config_dir / cfg["output"]["trajectories_dir"] / condition
    traj_path = traj_dir / "trajectories.jsonl"

    print(f"\n{'='*60}")
    print(f"Condition: {condition}   ({len(records)} questions)")
    print(f"Output: {traj_path}")
    print(f"{'='*60}")

    top_k = cfg["retrieval"]["top_k"]
    max_loops = cfg["retrieval"]["max_loops"]
    strategy = cfg["retrieval"]["followup_strategy"]
    spacy_model = cfg["stream_b"]["spacy_model"]
    dist_n = cfg["robustness"]["distractor_n"]
    dist_seed = cfg["robustness"]["distractor_seed"]
    pert_prob = cfg["robustness"]["ranking_perturbation_prob"]
    pert_seed = cfg["robustness"]["ranking_perturbation_seed"]
    all_records = records  # All records available for distractor sampling.

    if condition == "normal":
        extra_fn = None
    elif condition == "distractor":
        def extra_fn(record):
            return sample_distractors(record, all_records, n_distractors=dist_n, seed=dist_seed)
    elif condition == "ranking_degraded":
        # Ranking degradation is applied inside RetrievalSession.
        # We pass a special extra_fn marker; the generator handles it.
        extra_fn = None
        # Note: for ranking_degraded we need a modified retrieval session.
        # We handle this by monkey-patching the run() method via a wrapper.
        # See _make_ranking_degraded_generator below.

    if condition == "ranking_degraded":
        _generate_ranking_degraded(
            records, traj_path, top_k, max_loops, strategy, spacy_model,
            pert_prob, pert_seed, force
        )
    else:
        generate_and_save_trajectories(
            records,
            output_path=traj_path,
            top_k=top_k,
            max_loops=max_loops,
            strategy=strategy,
            spacy_model=spacy_model,
            extra_passages_fn=extra_fn,
            force=force,
        )


def _generate_ranking_degraded(
    records, traj_path, top_k, max_loops, strategy, spacy_model,
    pert_prob, pert_seed, force
):
    """Generate trajectories with ranking perturbation."""
    from pathlib import Path as P
    import json
    from src.retriever import RetrievalSession
    from src.labels import label_trajectory

    traj_path = P(traj_path)
    if traj_path.exists() and not force:
        print(f"Trajectories already exist at {traj_path}. Skipping (use --force to overwrite).")
        return

    traj_path.parent.mkdir(parents=True, exist_ok=True)
    trajectories = []

    try:
        from tqdm import tqdm
        iterator = tqdm(records, desc="Generating (ranking_degraded)", unit="q")
    except ImportError:
        iterator = records

    for record in iterator:
        session = RetrievalSession(
            record, top_k=top_k, max_loops=max_loops,
            strategy=strategy, spacy_model=spacy_model
        )
        # Run and perturb each step's results.
        raw_steps = _run_with_perturbation(session, record, pert_prob, pert_seed)
        labelled_steps = label_trajectory(raw_steps, record)
        trajectories.append({
            "question_id": record["_id"],
            "question": record["question"],
            "answer": record["answer"],
            "type": record.get("type", "unknown"),
            "steps": labelled_steps,
        })

    with traj_path.open("w") as fh:
        for t in trajectories:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"Saved {len(trajectories)} trajectories to {traj_path}")


def _run_with_perturbation(session, record, pert_prob, pert_seed):
    """Run RetrievalSession but perturb rankings at each step."""
    from src.retriever import RetrievalSession
    from src.robustness import perturb_ranking

    question = record["question"]
    seen_ids = set()
    seen_entities = set()
    accumulated_texts = []
    accumulated_ids = []
    trajectory = []
    current_query = question

    for step in range(session._max_loops):
        results = session._index.retrieve(
            current_query, top_k=session._top_k, exclude_ids=seen_ids
        )
        if not results:
            break

        # Apply ranking perturbation.
        results = perturb_ranking(
            results, step, record["_id"], pert_prob, pert_seed
        )

        step_ids = [r["doc_id"] for r in results]
        step_texts = [r["text"] for r in results]
        step_scores = [r["score"] for r in results]

        for doc_id, text in zip(step_ids, step_texts):
            if doc_id not in seen_ids:
                accumulated_ids.append(doc_id)
                accumulated_texts.append(text)
                seen_ids.add(doc_id)

        trajectory.append({
            "step": step,
            "query": current_query,
            "retrieved_doc_ids": step_ids,
            "retrieved_texts": step_texts,
            "bm25_scores": step_scores,
            "accumulated_doc_ids": list(accumulated_ids),
            "accumulated_evidence": " ".join(accumulated_texts),
        })

        if session._strategy == "entity_augmented":
            current_query, seen_entities = session._index.entity_augmented_query(
                question, step_texts, seen_entities
            )

    return trajectory


def main() -> None:
    args = parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path(__file__).parent.parent / config_path

    with config_path.open() as fh:
        cfg = yaml.safe_load(fh)

    mode = "debug" if args.debug else cfg.get("mode", "full")
    n = cfg["data"]["debug_n"] if mode == "debug" else cfg["data"]["full_n"]

    gold_path = config_path.parent / cfg["data"]["gold_json"]
    records = load_gold_json(gold_path)[:n]

    conditions = ["normal", "distractor", "ranking_degraded"] if args.all else [args.condition]

    for condition in conditions:
        run_condition(condition, records, cfg, config_path.parent, force=args.force)

    print("\nDone. Next step:")
    print("  python scripts/train_controller.py --config config.yaml")


if __name__ == "__main__":
    main()
