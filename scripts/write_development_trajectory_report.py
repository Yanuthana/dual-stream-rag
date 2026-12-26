"""Write the development trajectory report from validated generation outputs.

Usage:
    python scripts/write_development_trajectory_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import CONDITIONS, load_config, load_jsonl, resolve_path


def mean(values):
    if not values:
        return None
    return sum(values) / len(values)


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value):
    return f"{value:.1f}"


def storage_bytes(root: Path) -> dict[str, int]:
    sizes = {}
    total = 0
    for path in sorted(root.rglob("*")):
        if path.is_file():
            sizes[str(path.relative_to(root))] = path.stat().st_size
            total += path.stat().st_size
    sizes["TOTAL"] = total
    return sizes


def condition_diagnostics(root: Path, split: str) -> dict:
    normal = {
        row["question_id"]: row
        for row in load_jsonl(root / split / "normal" / "trajectories.jsonl")
    }
    out = {}
    for condition in CONDITIONS:
        rows = load_jsonl(root / split / condition / "trajectories.jsonl")
        changed = 0
        later_first = 0
        compared = 0
        delayed = []
        for row in rows:
            base = normal[row["question_id"]]
            compared += 1
            base_ids = [step["retrieved_sentence_ids"] for step in base["runtime"]["steps"]]
            cond_ids = [step["retrieved_sentence_ids"] for step in row["runtime"]["steps"]]
            if base_ids != cond_ids:
                changed += 1
            base_first = base["supervision"]["first_sufficient_step"]
            cond_first = row["supervision"]["first_sufficient_step"]
            if base_first is not None and cond_first is not None:
                delayed.append(cond_first - base_first)
                if cond_first > base_first:
                    later_first += 1
        out[condition] = {
            "retrieved_sequence_differs_from_normal": changed,
            "questions_compared": compared,
            "first_sufficient_later_than_normal": later_first,
            "mean_first_sufficient_delta_vs_normal": (
                sum(delayed) / len(delayed) if delayed else None
            ),
        }
    ranking_rows = load_jsonl(root / split / "ranking_degraded" / "trajectories.jsonl")
    perturbed = sum(
        1
        for row in ranking_rows
        for step in row["runtime"]["steps"]
        if step["ranking_perturbed"]
    )
    steps = sum(row["runtime"]["n_steps"] for row in ranking_rows)
    out["ranking_degraded"]["perturbed_steps"] = perturbed
    out["ranking_degraded"]["total_steps"] = steps
    return out


def main() -> None:
    cfg = load_config("data/expanded/trajectory_config.yaml")
    root = resolve_path(cfg["outputs"]["root"])
    validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
    generation = json.loads((root / "generation_manifest.json").read_text(encoding="utf-8"))
    analyses = validation["analyses"]
    diagnostics = {
        split: condition_diagnostics(root, split) for split in ("train", "validation")
    }
    sizes = storage_bytes(root)

    lines = []
    lines.append("# Development retrieval trajectory report")
    lines.append("")
    lines.append(
        "Complete retrieval trajectories and ground-truth sufficiency labels for the "
        "expanded HotpotQA development splits. Counts below were calculated from the "
        "generated files. They are retrieval-environment diagnostics, not controller results."
    )
    lines.append("")
    lines.append("## 1. Existing retrieval pipeline audit")
    lines.append("")
    lines.append(
        "The frozen prototype retrieves from a closed HotpotQA context. Each question "
        "has its own BM25 index over sentences, identified as `TITLE|||SENT_IDX`. "
        "Loop 0 queries with the original question. Later loops append up to five new "
        "spaCy named entities from the previous step. Already retrieved sentence ids "
        "are excluded, so evidence accumulation is strictly cumulative. The prototype "
        "budget is `top_k=3` and `max_loops=6`. Trajectory generation already ignored "
        "the stopping controller; this step kept that behaviour and recorded richer state."
    )
    lines.append("")
    lines.append("Reusable without changing retrieval behaviour:")
    lines.append("")
    lines.append("- `src/retriever.py` BM25 index, exclusion, and entity-augmented queries")
    lines.append("- `src/robustness.py` condition definitions")
    lines.append("- `config.yaml` retrieval and robustness settings")
    lines.append("- sealed-path guard in `src/data_loader.py`")
    lines.append("")
    lines.append("Prototype trajectory caches under `outputs/trajectories/` were not reused. "
                 "They cover the earlier 100-question training split, use a thinner schema, "
                 "and seed distractor and ranking RNGs with process-dependent `hash()`.")
    lines.append("")
    lines.append("Methodological issues identified before generation:")
    lines.append("")
    lines.append(
        "- Prototype labels match supporting sentences by substring search in concatenated "
        "evidence. Development labels use `(title, sentence_index)` identifiers, which is "
        "the actual retrieval unit."
    )
    lines.append(
        "- Prototype `hash()` seeding is not reproducible across processes unless "
        "`PYTHONHASHSEED` is fixed. Development generation uses SHA-256."
    )
    lines.append(
        "- Ranking degradation shuffles only the already retrieved top-3. It does not "
        "change that step's retrieved set. It can change later queries because entity "
        "order depends on sentence order."
    )
    lines.append(
        "- There is no delayed-supporting-evidence condition in the prototype. None was added."
    )
    lines.append(
        "- Prototype sentence ids are `TITLE|||SENT_IDX`. Distractor injection can add a "
        "passage whose title already exists in the question context. One training question "
        "hit that collision and retrieved the same id twice in one step. Development "
        "generation now skips injected titles that are already present, then regenerates "
        "the distractor trajectories."
    )
    lines.append("")
    lines.append("## 2. Existing retrieval conditions and configurations")
    lines.append("")
    lines.append("| Condition | Purpose | How retrieval changes | Gold used to build the environment? | Seed |")
    lines.append("|---|---|---|---|---|")
    lines.append("| `normal` | Baseline closed-corpus BM25 | Original question context only | No | Retrieval itself is deterministic |")
    lines.append("| `distractor` | Noisier candidate pool | Adds 20 real passages from other questions in the same development split, excluding passages that contain a required supporting sentence | Yes, only to filter injected passages | 42, SHA-256 question offset |")
    lines.append("| `ranking_degraded` | Weaker ranking | With probability 0.3, shuffles the retrieved top-3 and rewrites scores by shuffled rank | No | 42, SHA-256 question offset plus step |")
    lines.append("")
    lines.append(
        "Limitations: the corpus is the HotpotQA distractor context, not open Wikipedia. "
        "Distractors are other questions' passages, not live search noise. Ranking "
        "degradation is a within-step shuffle, not a different retriever. Follow-up "
        "queries are a named-entity heuristic, not a sub-question planner."
    )
    lines.append("")
    lines.append("## 3. Changes made to support the expanded dataset")
    lines.append("")
    lines.append(
        "A separate development generator writes train and validation trajectories for "
        "all 1,300 development questions. It loads `data/expanded/train.json` and "
        "`data/expanded/validation.json`, checks ids against `split_manifest.json`, and "
        "refuses sealed paths. Runtime fields and supervision fields are stored in "
        "separate objects. Labels are also written to `labels.jsonl`. Distractor "
        "sampling now requires unique passage titles so sentence identifiers stay unique."
    )
    lines.append("")
    lines.append("## 4. Pilot experiment findings")
    lines.append("")
    lines.append(
        "See `reports/pilot_trajectory_report.md`. The 20-question pilot passed validation. "
        "Normal and ranking-degraded pilot trajectories were reused. Distractor trajectories "
        "were regenerated after the title-collision fix."
    )
    lines.append("")
    lines.append("## 5. Full trajectory generation results")
    lines.append("")
    lines.append("| Split | Retrieval condition | Questions | Trajectories | Retrieval states | Sufficient states | Insufficient states |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for split in ("train", "validation"):
        for condition in CONDITIONS:
            row = analyses[split][condition]
            lines.append(
                f"| {split} | {condition} | {row['questions']} | {row['trajectories']} | "
                f"{row['retrieval_states']} | {row['sufficient_states']} | {row['insufficient_states']} |"
            )
    lines.append("")
    lines.append("## 6. Ground-truth labelling methodology")
    lines.append("")
    lines.append(
        "A state is CONTINUE / insufficient if any annotated supporting `(title, sentence_index)` "
        "is absent from the accumulated retrieved sentences. It is STOP / sufficient only when "
        "every annotated supporting sentence id is present. Document-title overlap is recorded "
        "separately and is not treated as coverage. Budget exhaustion is not labelled STOP. "
        "The label is an operational proxy for evidence sufficiency, not proof that an answer "
        "can be generated."
    )
    lines.append("")
    lines.append(
        f"Identifier labels disagreed with the prototype substring labels on "
        f"{validation['substring_label_disagreements']} of {validation['labelled_states']} states."
    )
    lines.append(
        "The disagreeing state is training distractor question `5a7cb8c95542996dd594b9bc` at step 1. "
        "The missing supporting sentence from `Long Island Ducks` has the same text as a retrieved "
        "`Somerset Patriots` sentence, so substring matching marked the state sufficient even though "
        "the annotated sentence id was not retrieved. Identifier matching correctly kept CONTINUE."
    )
    lines.append("")
    lines.append("## 7. Condition-specific retrieval statistics")
    lines.append("")
    lines.append("| Split | Condition | Questions reaching sufficiency (%) | Questions never reaching sufficiency (%) | Average first sufficient step among successful trajectories | Average final evidence coverage |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for split in ("train", "validation"):
        for condition in CONDITIONS:
            row = analyses[split][condition]
            lines.append(
                f"| {split} | {condition} | {pct(row['pct_reaching_sufficiency'])} | "
                f"{pct(row['pct_never_reaching_sufficiency'])} | "
                f"{fmt(row['avg_first_sufficient_step'])} | {fmt(row['avg_final_coverage'])} |"
            )
    lines.append("")
    lines.append("Combined development set (train + validation):")
    lines.append("")
    lines.append("| Condition | Questions reaching sufficiency (%) | Questions never reaching sufficiency (%) | Average first sufficient step among successful trajectories | Average final evidence coverage |")
    lines.append("|---|---:|---:|---:|---:|")
    root = resolve_path(cfg["outputs"]["root"])
    for condition in CONDITIONS:
        reach = 0
        never = 0
        first_steps = []
        coverages = []
        n_questions = 0
        for split in ("train", "validation"):
            for row in load_jsonl(root / split / condition / "trajectories.jsonl"):
                n_questions += 1
                coverages.append(float(row["supervision"]["final_coverage_ratio"]))
                if row["supervision"]["sufficient_evidence_reached"]:
                    reach += 1
                    first_steps.append(float(row["supervision"]["first_sufficient_step"]))
                else:
                    never += 1
        lines.append(
            f"| {condition} | {pct(100.0 * reach / n_questions)} | {pct(100.0 * never / n_questions)} | "
            f"{fmt(mean(first_steps))} | {fmt(mean(coverages))} |"
        )
    lines.append("")
    lines.append("Bridge and comparison breakdown:")
    lines.append("")
    lines.append("| Split | Condition | Type | Questions | Reaching sufficiency (%) | Average first sufficient step | Average final coverage |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for split in ("train", "validation"):
        for condition in CONDITIONS:
            for qtype, row in analyses[split][condition]["by_type"].items():
                lines.append(
                    f"| {split} | {condition} | {qtype} | {row['questions']} | "
                    f"{pct(row['pct_reaching_sufficiency'])} | "
                    f"{fmt(row['avg_first_sufficient_step'])} | {fmt(row['avg_final_coverage'])} |"
                )
    lines.append("")
    lines.append("Condition comparison against normal retrieval:")
    lines.append("")
    for split in ("train", "validation"):
        lines.append(f"### {split}")
        lines.append("")
        for condition in CONDITIONS:
            diag = diagnostics[split][condition]
            lines.append(
                f"- `{condition}`: retrieved sentence-id sequence differed from normal on "
                f"{diag['retrieved_sequence_differs_from_normal']} / {diag['questions_compared']} questions. "
                f"Among questions that reached sufficiency in both conditions, first sufficient step "
                f"was later than normal on {diag['first_sufficient_later_than_normal']} questions; "
                f"mean first-step delta = {fmt(diag['mean_first_sufficient_delta_vs_normal'])}."
            )
        rank = diagnostics[split]["ranking_degraded"]
        lines.append(
            f"- Ranking perturbation fired on {rank['perturbed_steps']} / {rank['total_steps']} steps."
        )
        lines.append("")
    lines.append("## 8. Sufficient and insufficient state distributions")
    lines.append("")
    lines.append("See the generation summary table. Sufficient states are retrieval steps whose accumulated sentence ids cover every annotated supporting fact.")
    lines.append("")
    lines.append("## 9. Retrieval failure and exhaustion analysis")
    lines.append("")
    lines.append("| Split | Condition | Failures | Budget exhausted | Environment exhausted | Average trajectory length | Runtime (sec) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for split in ("train", "validation"):
        for condition in CONDITIONS:
            row = analyses[split][condition]
            lines.append(
                f"| {split} | {condition} | {row['retrieval_failures']} | {row['budget_exhausted']} | "
                f"{row['environment_exhausted']} | {fmt(row['avg_trajectory_length'])} | "
                f"{fmt(row['retrieval_runtime_sec'], 2)} |"
            )
    lines.append("")
    lines.append("## 10. Runtime and storage requirements")
    lines.append("")
    lines.append(
        f"Latest generation-manifest wall time: {fmt(generation.get('elapsed_sec'), 2)} seconds. "
        "The first full pass reused the 20 pilot training trajectories. Distractor files were "
        "later regenerated after the title-collision fix."
    )
    lines.append("")
    lines.append(f"Output directory size: {sizes['TOTAL'] / 1e6:.2f} MB.")
    lines.append("")
    lines.append("## 11. Data leakage verification")
    lines.append("")
    lines.append(
        "Runtime objects contain question text, queries, retrieved sentences, scores, and "
        "timings. Answers, supporting facts, and sufficiency labels are stored under "
        "`supervision` and in `labels.jsonl`. Future feature extraction must read only "
        "`runtime` fields. Gold supporting facts were used to filter distractor passages "
        "and to compute labels. They were not passed to BM25, query reformulation, or a "
        "stopping controller. Fresh-test ids from the split manifest were used only as an "
        "exclusion check. The sealed file was not opened."
    )
    lines.append("")
    lines.append("## 12. Automated validation results")
    lines.append("")
    lines.append("| Verification check | Expected result | Actual result | Status |")
    lines.append("|---|---|---|---|")
    for item in validation["checks"]:
        lines.append(
            f"| {item['check']} | {item['expected']} | {item['actual']} | {item['status']} |"
        )
    lines.append("")
    lines.append("## 13. Created or modified files")
    lines.append("")
    created = [
        "data/expanded/trajectory_config.yaml",
        "src/development_trajectories.py",
        "scripts/generate_development_trajectories.py",
        "scripts/validate_development_trajectories.py",
        "scripts/write_development_trajectory_report.py",
        "tests/test_development_trajectories.py",
        "outputs/expanded/trajectories/",
        "reports/pilot_trajectory_report.md",
        "reports/development_trajectory_report.md",
    ]
    for path in created:
        lines.append(f"- `{path}`")
    lines.append("")
    lines.append("Original prototype source files, configs, and trajectory caches were not rewritten.")
    lines.append("")
    lines.append("## 14. Reproduction instructions")
    lines.append("")
    lines.append("```bash")
    lines.append("python scripts/generate_development_trajectories.py --pilot --force")
    lines.append("python scripts/validate_development_trajectories.py --pilot")
    lines.append("python scripts/generate_development_trajectories.py --all --force")
    lines.append("python scripts/validate_development_trajectories.py --all")
    lines.append("python scripts/write_development_trajectory_report.py")
    lines.append("python tests/test_development_trajectories.py")
    lines.append("```")
    lines.append("")
    lines.append("## 15. Known limitations and unresolved issues")
    lines.append("")
    lines.append("- Closed-corpus HotpotQA retrieval is not open-domain search.")
    lines.append("- Entity-augmented queries are a simplified follow-up heuristic.")
    lines.append("- Distractor injection uses gold supporting sentences to keep required evidence out of injected passages.")
    lines.append("- Ranking degradation does not change the current step's retrieved set.")
    lines.append("- No delayed-evidence condition exists in the prototype, so none was generated.")
    lines.append("- Supporting-fact coverage is a proxy label.")
    lines.append("- Candidate rankings store ids and scores, not the unused candidate sentence text.")
    lines.append("- Offline trajectories keep later steps even after sufficiency, so they do not measure the interactive benefit of stopping.")
    lines.append("")

    report_path = resolve_path(cfg["outputs"]["reports_dir"]) / "development_trajectory_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    diagnostics_path = root / "condition_diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")
    print(f"Wrote {diagnostics_path}")


if __name__ == "__main__":
    main()
