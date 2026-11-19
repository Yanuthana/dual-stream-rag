"""trajectory_generator.py — Generate and cache retrieval trajectories.

OFFLINE REPLAY PRINCIPLE (documented limitation)
-------------------------------------------------
Trajectories are generated once and saved to disk.  All stopping controllers
are then evaluated on the same fixed trajectories.

This means:
  - A controller that stops early at step k cannot alter steps k+1, k+2, …
    because those steps were pre-computed assuming retrieval continued.
  - This underestimates the benefit of early stopping in a real interactive
    system (where stopping early would skip subsequent queries entirely).
  - It is however fair for comparing stopping rules under identical retrieval
    conditions, and is standard practice in offline RAG evaluation.

A trajectory file is a JSONL file — one JSON object per question — stored at:
  outputs/trajectories/{condition}/trajectories.jsonl

Each JSON object has:
  question_id, question, answer, type, steps[]

Each step dict has:
  step, query, retrieved_doc_ids, retrieved_texts, bm25_scores,
  accumulated_doc_ids, accumulated_evidence, label{}

The label sub-dict (from labels.py):
  evidence_sufficient, covered_facts, missing_facts, coverage_fraction
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data_loader import HotpotRecord, load_gold_json
from src.labels import label_trajectory
from src.retriever import RetrievalSession


def generate_trajectory(
    record: HotpotRecord,
    top_k: int = 3,
    max_loops: int = 6,
    strategy: str = "entity_augmented",
    spacy_model: str = "en_core_web_sm",
    extra_passages: list[tuple[str, list[str]]] | None = None,
) -> dict[str, Any]:
    """Generate a labelled retrieval trajectory for one question.

    Args:
        record: HotpotQA record.
        top_k: Documents retrieved per loop.
        max_loops: Maximum retrieval loops.
        strategy: Follow-up query strategy.
        spacy_model: spaCy model name for entity augmentation.
        extra_passages: Additional passages injected for robustness experiments.

    Returns:
        Trajectory dict ready for JSON serialisation.
    """
    session = RetrievalSession(
        record,
        top_k=top_k,
        max_loops=max_loops,
        strategy=strategy,
        spacy_model=spacy_model,
        extra_passages=extra_passages,
    )
    raw_steps = session.run()
    labelled_steps = label_trajectory(raw_steps, record)

    return {
        "question_id": record["_id"],
        "question": record["question"],
        "answer": record["answer"],
        "type": record.get("type", "unknown"),
        "steps": labelled_steps,
    }


def generate_and_save_trajectories(
    records: list[HotpotRecord],
    output_path: str | Path,
    top_k: int = 3,
    max_loops: int = 6,
    strategy: str = "entity_augmented",
    spacy_model: str = "en_core_web_sm",
    extra_passages_fn=None,
    force: bool = False,
    show_progress: bool = True,
) -> list[dict[str, Any]]:
    """Generate trajectories for all records and save to a JSONL file.

    Args:
        records: List of HotpotQA records.
        output_path: Path to the output .jsonl file.
        top_k: Documents per loop.
        max_loops: Maximum loops.
        strategy: Follow-up query strategy.
        spacy_model: spaCy model.
        extra_passages_fn: Optional callable(record) -> list[(title, sents)]
                           that returns additional passages for each question.
        force: If False, skip generation if the output file already exists.
        show_progress: Print progress to stdout.

    Returns:
        List of trajectory dicts (also written to disk).
    """
    output_path = Path(output_path)

    if output_path.exists() and not force:
        print(f"Trajectories already exist at {output_path}. Loading from cache.")
        return load_trajectories(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    trajectories: list[dict[str, Any]] = []

    try:
        from tqdm import tqdm
        iterator = tqdm(records, desc="Generating trajectories", unit="q")
    except ImportError:
        iterator = records

    for record in iterator:
        extra = extra_passages_fn(record) if extra_passages_fn else None
        traj = generate_trajectory(
            record,
            top_k=top_k,
            max_loops=max_loops,
            strategy=strategy,
            spacy_model=spacy_model,
            extra_passages=extra,
        )
        trajectories.append(traj)

    with output_path.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(traj, ensure_ascii=False) + "\n")

    if show_progress:
        print(f"Saved {len(trajectories)} trajectories to {output_path}")

    return trajectories


def load_trajectories(path: str | Path) -> list[dict[str, Any]]:
    """Load trajectories from a JSONL file.

    Args:
        path: Path to the .jsonl file.

    Returns:
        List of trajectory dicts.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trajectory file not found at {path}.\n"
            "Run scripts/generate_trajectories.py first."
        )

    trajectories = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                trajectories.append(json.loads(line))
    return trajectories
