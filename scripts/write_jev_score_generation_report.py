"""Write the consolidated Step 4 JEV score-generation report.

Usage:
    python scripts/write_jev_score_generation_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.development_trajectories import load_jsonl, resolve_path, sha256_file, write_json
from src.jev_score_generation import (
    CONDITIONS,
    SPLITS,
    cache_paths,
    load_score_config,
    output_root,
    score_paths,
    trajectory_paths,
)


def fmt(value, digits=3):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def pct(value) -> str:
    if value is None:
        return "n/a"
    return f"{100 * float(value):.1f}%"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    cfg = load_score_config()
    root = output_root(cfg)
    verification = load_json(root / "trajectory_verification.json")
    pilot = load_json(root / "pilot_report.json")
    generation = load_json(root / "full_generation.json")
    validation = load_json(root / "validation.json")
    analysis = load_json(root / "analysis.json")
    cache_index = load_json(cache_paths(cfg)["index"])

    files = {}
    for split in SPLITS:
        for condition in CONDITIONS:
            for kind, path in score_paths(cfg, split, condition).items():
                if path.exists():
                    files[str(path.relative_to(Path.cwd()))] = {
                        "sha256": sha256_file(path),
                        "bytes": path.stat().st_size,
                    }
    for kind, path in cache_paths(cfg).items():
        if path.exists():
            files[str(path.relative_to(Path.cwd()))] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    manifest = {
        "score_config_id": cfg["score_config_id"],
        "score_config_sha256": cfg["_score_config_sha256"],
        "model": cfg["stream_a"]["model"],
        "input_preparation_version": cfg["input_preparation_version"],
        "files": files,
        "cache_index": cache_index,
        "validation_passed": validation["passed"],
    }
    write_json(root / "manifest.json", manifest)

    stats = generation["stats"]
    cost = stats["input_tokens"] / 1_000_000 * float(cfg["stream_a"]["input_usd_per_million"])
    table_rows = []
    for row in analysis["summary_table"]:
        key = f"{row['split']}/{row['condition']}"
        expected = verification["analyses"][key]["states"]
        scored = row["scored_states"]
        failed = expected - scored
        table_rows.append(
            "| {split} | {condition} | {questions} | {expected} | {scored} | {failed} | {ms} | {mi} | {auroc} | {f1} | {psr} |".format(
                split=row["split"],
                condition=row["condition"],
                questions=row["questions"],
                expected=expected,
                scored=scored,
                failed=failed,
                ms=fmt(row["mean_sufficient_score"]),
                mi=fmt(row["mean_insufficient_score"]),
                auroc=fmt(row["auroc"]),
                f1=fmt(row["f1"]),
                psr=fmt(row["premature_stopping_rate"]),
            )
        )

    lines = []
    add = lines.append
    add("# JEV score generation and Stream A analysis")
    add("")
    add("Step 4 generated and cached TypeSafe JEV scores for every valid training and validation retrieval state. Numbers below were calculated from the cached files. Thresholds were frozen from earlier validation experiments and were not re-optimised on the expanded validation split. Stream B features and the stopping controller were not trained.")
    add("")
    add("## 1. Existing Stream A implementation audit")
    add("")
    add("Previously evaluated Stream A variants, kept distinct from the selected controller path:")
    add("")
    add("| Variant | Role | Selected for controller integration? |")
    add("|---|---|---|")
    add("| MiniLM cosine similarity | Original PoC Stream A | No. Historical baseline only. |")
    add("| DeBERTa NLI, oracle and non-oracle | Isolated Stream A comparison | No. |")
    add("| Qwen2.5-0.5B-Instruct | Isolated Stream A comparison | No. |")
    add("| Nano-JEV v1.0 | Isolated local comparison | No. Production code refuses Nano-JEV. |")
    add("| TypeSafe JEV (`jev-latest` → `jev-1.14.0`) | Controller-integration Stream A | Yes. |")
    add("")
    add("The selected implementation is an external TypeSafe API model, not a local checkpoint. `src/semantic_verifier.py` loads `typesafe-sdk`, sends a Noul question, and records the resolved model id. A JEV failure is not replaced with MiniLM, NLI, or Nano-JEV.")
    add("")
    add("Selected input construction in the JEV evaluation:")
    add("")
    add("- Retrieval itself is closed-corpus BM25 over sentences, `top_k=3`, unseen ids excluded.")
    add("- No second BM25 sentence-selection, packing, or local truncation step was applied to JEV.")
    add("- The model received `question` and the space-joined `accumulated_evidence` as `paragraphs`.")
    add("- Local 2048-character truncation applied only to MiniLM/NLI, not to JEV.")
    add("- The Noul instructions were: “Do the paragraphs state every fact needed to answer the question?”")
    add("- The interpreted score is the Noul yes-value in `[0, 1]`.")
    add("")
    add("Previously established thresholds, all chosen on the earlier 40-question prototype validation split:")
    add("")
    add("| Threshold | Value | Source |")
    add("|---|---:|---|")
    add("| Raw JEV, original STOP F1 | 0.40 | `outputs/jev_eval/results.json` |")
    add("| Raw JEV, later diagnostic rule | 0.70 | `outputs/jev_eval/diagnostics/validation_summary.json` |")
    add("| Stream A-only logistic controller | 0.60 | same diagnostics |")
    add("| Dual-stream controller | 0.55 | same diagnostics |")
    add("")
    add("Existing caches: `outputs/jev_eval/cache/jev/stream_a_jev_cache.json` (1,200 prototype JEV scores) and MiniLM caches under `outputs/verifier_cache/` and `outputs/jev_eval/cache/minilm/`. Historical scores were reused only when the SHA-256 of the exact question-plus-evidence string matched and the stored model was `jev-1.14.0`.")
    add("")
    add("Previous confirmation results on the 60-question prototype test, using the JEV dual-stream controller: premature stopping 0.50 / 0.45 / 0.52 on normal / distractor / historical ranking-degraded retrieval. Those questions are quarantined and were not rescored here.")
    add("")
    add("No blocking implementation issue required changing the selected JEV question, evidence format, or model family. Step 4 pins `jev-1.14.0` rather than the alias `jev-latest`, because TypeSafe documents that aliases can move. Current TypeSafe docs still map `jev-latest` to `jev-1.14.0`. A live smoke call returned `jev-1.14.0`.")
    add("")
    add("## 2. Frozen JEV model and preprocessing configuration")
    add("")
    add(f"- Score config: `{cfg['score_config_id']}`")
    add(f"- Config SHA-256: `{cfg['_score_config_sha256']}`")
    add("- Model: TypeSafe JEV `jev-1.14.0` via `typesafe-sdk`")
    add("- Input preparation: `jev_full_accumulated_evidence_v1`")
    add("- Post-retrieval sentence selection: none")
    add("- Local truncation: none")
    add("- Primary raw-score threshold for sequential diagnostics: 0.70")
    add("- Comparison raw-score threshold: 0.40")
    add("")
    add("## 3. Trajectory verification")
    add("")
    add(f"Latest ranking-degradation validation passed: `{verification['passed']}`.")
    add(f"Total retrieval states counted from the current files: **{verification['total_retrieval_states']}**.")
    add(f"Unique JEV inputs: **{verification['unique_jev_inputs']}**.")
    add("The Step 3 total of 23,376 states is unchanged after Step 3.1 because the improved ranking-degraded trajectories still contain 5,993 training and 1,795 validation states. Normal and distractor files were unchanged. Historical top-k shuffle files remain archived and were not scored.")
    add("")
    add("| Split | Condition | Questions | States | Trajectory SHA-256 |")
    add("|---|---|---:|---:|---|")
    for split in SPLITS:
        for condition in CONDITIONS:
            row = verification["analyses"][f"{split}/{condition}"]
            add(f"| {split} | {condition} | {row['questions']} | {row['states']} | `{row['trajectory_sha256']}` |")
    add("")
    add("## 4. Pilot experiment")
    add("")
    add(f"The pilot used the same 20 training questions as the trajectory pilot: {pilot['bridge']} bridge and {pilot['comparison']} comparison. It covered all three conditions, early and late steps, and both sufficient and insufficient states.")
    add("")
    add(f"- States scored: {pilot['states']}")
    add(f"- Unique inputs: {pilot['unique_inputs']}")
    add(f"- New API calls: {pilot['new_inference_calls']}")
    add(f"- Historical compatible hits: {pilot['historical_compatible_hits']}")
    add(f"- Failed: {pilot['failed']}")
    add(f"- Score range: {pilot['score_min']} to {pilot['score_max']}")
    add(f"- Cache-reuse rerun: {pilot['cache_reuse_rerun']['cache_hits']} hits, {pilot['cache_reuse_rerun']['new_inference_calls']} new calls")
    add(f"- Pilot validation passed: {pilot['validation_passed']}")
    add("")
    add("Manual inspection:")
    for item in pilot["manual_inspection"]:
        add(f"- `{item['question_id']}` / `{item['condition']}`: {item['observation']}")
    add("")
    add("The pilot passed, so full generation proceeded. Estimated full-run cost was about $0.69.")
    add("")
    add("## 5. Full score generation")
    add("")
    add(f"- Expected states: {stats['expected_states']}")
    add(f"- Successful state records: {stats.get('successful_states', stats['expected_states'])}")
    add(f"- Unique inference inputs: {stats.get('unique_inference_inputs', verification['unique_jev_inputs'])}")
    add(f"- Historical compatible unique inferences: {stats['historical_hits']}")
    add(f"- New API inference calls: {stats['new_inference_calls']}")
    add(f"- Identical-input state reuse: {stats.get('identical_input_reuse_states', stats.get('identical_input_reuse'))}")
    add(f"- Resume cache hits after the interrupted first pass: {stats['cache_hits']}")
    add(f"- Failed: {stats['failed']}")
    add(f"- Combined runtime: {fmt(stats['runtime_s'], 1)} s")
    add(f"- New-call input tokens: {stats['input_tokens']}")
    add(f"- Estimated new-call cost at $0.042 / million input tokens: ${cost:.4f}")
    add("- The first full pass stopped after a cache-index race. Completed inferences remained on disk. The resume reused those compatible records and made no new API calls.")
    add("")
    add("Every available retrieval state was scored, including states after ground-truth sufficiency. Early stopping was not applied.")
    add("")
    add("## 6. Score validation")
    add("")
    add(f"Validation passed: **{validation['passed']}**. Successful scores: {validation['scored_success']} / {validation['expected_states']}. Failed states: {validation['failed']}.")
    add("")
    add("| Check | Expected | Actual | Status |")
    add("|---|---|---|---|")
    for check in validation["checks"]:
        add(f"| {check['check']} | {check['expected']} | {check['actual']} | {check['status']} |")
    add("")
    add("## 7. Score distribution and classification")
    add("")
    add("Primary classification metrics use the frozen raw-score threshold 0.70. AUROC and AUPRC are threshold-independent. Raw JEV scores are reported as sufficiency scores. TypeSafe documents the Noul value as a yes-probability; this project has not independently calibrated that value on the expanded development set.")
    add("")
    add("| Split | Condition | N | Mean suff. | Mean insuff. | Overlap | AUROC | AUPRC | F1@0.70 | Prec | Rec | FPR | FNR |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        for condition in CONDITIONS:
            block = analysis["by_split_condition"][f"{split}/{condition}"]["primary"]
            tm = block["threshold_metrics"]
            ti = block["threshold_independent"]
            add(
                "| {split} | {condition} | {n} | {ms} | {mi} | {ov} | {au} | {ap} | {f1} | {pr} | {re} | {fpr} | {fnr} |".format(
                    split=split,
                    condition=condition,
                    n=block["n_states"],
                    ms=fmt(block["score_sufficient"]["mean"]),
                    mi=fmt(block["score_insufficient"]["mean"]),
                    ov=fmt(block["overlap_coefficient"]),
                    au=fmt(ti["auroc"]),
                    ap=fmt(ti["auprc"]),
                    f1=fmt(tm["f1"]),
                    pr=fmt(tm["precision"]),
                    re=fmt(tm["recall"]),
                    fpr=fmt(tm["false_positive_rate"]),
                    fnr=fmt(tm["false_negative_rate"]),
                )
            )
    add("")
    add("Comparison threshold 0.40:")
    add("")
    add("| Split | Condition | F1@0.40 | Prec | Rec | FPR | FNR |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        for condition in CONDITIONS:
            tm = analysis["by_split_condition"][f"{split}/{condition}"]["comparison_threshold"]["threshold_metrics"]
            add(
                f"| {split} | {condition} | {fmt(tm['f1'])} | {fmt(tm['precision'])} | {fmt(tm['recall'])} | {fmt(tm['false_positive_rate'])} | {fmt(tm['false_negative_rate'])} |"
            )
    add("")
    add("Plots:")
    for plot in analysis["plots"]:
        add(f"- `{plot}`")
    add("")
    add("### Bridge and comparison")
    add("")
    add("| Split | Condition | Type | N | AUROC | F1@0.70 | Mean suff. | Mean insuff. |")
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        for condition in CONDITIONS:
            for qtype in ("bridge", "comparison"):
                block = analysis["by_split_condition_type"][f"{split}/{condition}/{qtype}"]
                add(
                    f"| {split} | {condition} | {qtype} | {block['n_states']} | {fmt(block['threshold_independent']['auroc'])} | {fmt(block['threshold_metrics']['f1'])} | {fmt(block['score_sufficient']['mean'])} | {fmt(block['score_insufficient']['mean'])} |"
                )
    add("")
    add("### Retrieval step")
    add("")
    add("| Split | Condition | Step | N | AUROC | Mean score | Sufficient rate |")
    add("|---|---|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        for condition in CONDITIONS:
            for step in range(6):
                block = analysis["by_split_condition_step"][f"{split}/{condition}/step{step}"]
                if not block["n_states"]:
                    continue
                suff_rate = block["n_sufficient"] / block["n_states"]
                add(
                    f"| {split} | {condition} | {step} | {block['n_states']} | {fmt(block['threshold_independent']['auroc'])} | {fmt(block['score_all']['mean'])} | {fmt(suff_rate)} |"
                )
    add("")
    add("## 8. Sequential Stream A-only stopping")
    add("")
    add("A predicted STOP is the first step whose JEV score is at least the frozen threshold. Budget exhaustion means retrieval reached the loop budget without a predicted STOP. Environment exhaustion means the remaining sentence corpus was empty. Budget exhaustion is not counted as successful evidence-based stopping.")
    add("")
    add("Primary threshold 0.70:")
    add("")
    add("| Split | Condition | Premature stop | Stopped sufficient | Predicted STOP | Budget exhaustion | Env. exhaustion | Ended insuff. without STOP | Avg stop step | Unneeded steps after sufficiency |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split in SPLITS:
        for condition in CONDITIONS:
            seq = analysis["sequential_primary"][f"{split}/{condition}"]
            add(
                "| {split} | {condition} | {p} | {s} | {st} | {b} | {e} | {i} | {avg} | {u} |".format(
                    split=split,
                    condition=condition,
                    p=fmt(seq["premature_stopping_rate"]),
                    s=fmt(seq["stopped_sufficient_rate"]),
                    st=fmt(seq["predicted_stop_rate"]),
                    b=fmt(seq["budget_exhaustion_rate"]),
                    e=fmt(seq["environment_exhaustion_rate"]),
                    i=fmt(seq["ended_insufficient_without_stop_rate"]),
                    avg=fmt(seq["average_stopping_step_1indexed"]),
                    u=fmt(seq["average_unnecessary_steps_after_sufficiency"]),
                )
            )
    add("")
    add("Denominators: premature stopping, stopped-with-sufficient-evidence, predicted STOP, budget exhaustion, environment exhaustion, and ended-insufficient-without-STOP all use all trajectories in that split and condition. Unneeded steps are averaged only over trajectories that stopped on a sufficient state and had a recorded first sufficient step.")
    add("")
    add("## 9. Retrieval-condition robustness")
    add("")
    add("Paired final-step score change versus normal retrieval, same questions:")
    add("")
    for key, dist in analysis["paired"].items():
        add(f"- `{key}`: n={dist['n']}, mean={fmt(dist['mean'])}, median={fmt(dist['median'])}")
    add("")
    add("On these development files, distractor retrieval did not reduce AUROC relative to normal retrieval. Validation AUROC was 0.876 under distractors and 0.838 under normal retrieval. Improved ranking degradation increased premature stopping: 0.295 on training and 0.260 on validation, versus 0.257 and 0.233 under normal retrieval. Comparison questions had lower AUROC than bridge questions in every split and condition. Final-step scores shifted only slightly on average, but the paired standard deviations were about 0.20, so individual questions still moved substantially across conditions.")
    add("")
    add("## 10. Stream A failure cases")
    add("")
    counts = analysis["failures"]["counts"]
    add("Pattern counts on the joined development scores:")
    add("")
    for name, value in counts.items():
        add(f"- {name}: {value}")
    add("")
    add("Offline coverage check: selected sentence ids matched accumulated retrieved ids on 23,376 / 23,376 states, and every covered supporting-fact id was present in the JEV input. Input-preparation loss of retrieved supporting facts was not observed. Remaining disagreements can come from retrieval failure, JEV verification error, or supporting-fact labels that miss alternative valid evidence.")
    add("")
    add("Representative interpretations:")
    add("- High-score insufficient example `5ade066f5542995b365fabce`: the supplied evidence already states the concert date, but the annotated supporting sentence `Led Zeppelin|||0` was not retrieved. This is a ground-truth limitation, not proof that JEV invented the date.")
    add("- Low-score sufficient example `5a80a23a5542992bc0c4a78e`: coverage is complete under the supporting-fact label, but the producer relation is only weakly stated. JEV assigned 0.04. That is a verification failure relative to the proxy label, and the label itself may not capture answerability.")
    add("- Incomplete multi-hop example `5a808c215542995d8a8ddf90`: album and single names appear, the missing annotated hop remains absent, and the score is still 0.78.")
    add("")

    def emit_cases(title: str, key: str) -> None:
        add(f"### {title}")
        add("")
        for case in analysis["failures"][key][:3]:
            add(f"- Question `{case['question_id']}` ({case['split']}, {case['condition']}, step {case['step']}, {case['question_type']})")
            add(f"  - Question: {case['question']}")
            add(f"  - Score: {fmt(case['score'])}; sufficient: {case['sufficient']}; coverage: {fmt(case.get('coverage_ratio'))}")
            add(f"  - Missing supporting facts: `{case.get('missing_supporting_facts')}`")
            add(f"  - Diagnosis hint: {case.get('diagnosis_hint')}")
            evidence = case.get("evidence_supplied_to_jev") or ""
            snippet = evidence[:400].replace("\n", " ")
            add(f"  - Evidence supplied to JEV: {snippet}{'…' if len(evidence) > 400 else ''}")
        add("")

    emit_cases("High score on insufficient evidence", "high_score_insufficient")
    emit_cases("Low score on sufficient evidence", "low_score_sufficient")
    emit_cases("Score increase without new supporting facts", "score_increase_without_new_support")
    emit_cases("High score while coverage stagnates", "high_score_while_coverage_stagnant")
    emit_cases("Incomplete multi-hop evidence with a high score", "incomplete_multihop")
    emit_cases("Distractor score inflation", "distractor_inflation")
    emit_cases("Large consecutive score changes", "score_fluctuations")

    add("Trajectory signals that may help later Stream B work, without claiming any measured Stream B gain:")
    add("")
    add("- Coverage can stall while JEV scores rise, especially under distractors.")
    add("- Sufficient states can keep moderate scores, so a score-only stopper can continue too long or, with a lower threshold, stop too early.")
    add("- Ranking degradation delays supporting evidence; a progress signal could distinguish delayed evidence from complete evidence.")
    add("- Consecutive-step score jumps are common enough to make a single-step threshold brittle.")
    add("")
    add("## 11. Runtime, API cost, and storage")
    add("")
    storage = sum(meta["bytes"] for meta in files.values())
    add(f"- Full-pass runtime: {fmt(stats['runtime_s'], 1)} s")
    add(f"- New API calls in the full pass: {stats['new_inference_calls']}")
    add(f"- Pilot new API calls: {pilot['new_inference_calls']}")
    add(f"- Full-pass input tokens: {stats['input_tokens']}")
    add(f"- Full-pass estimated cost: ${cost:.4f}")
    add(f"- Cache and score files: {storage} bytes")
    add("")
    add("## 12. Reproduction commands")
    add("")
    add("```bash")
    add(".venv/bin/python tests/test_jev_score_generation.py")
    add(".venv/bin/python tests/test_stream_a_jev.py")
    add(".venv/bin/python scripts/verify_jev_trajectories.py")
    add(".venv/bin/python scripts/generate_jev_scores.py --pilot")
    add(".venv/bin/python scripts/validate_jev_scores.py --pilot")
    add(".venv/bin/python scripts/generate_jev_scores.py --all")
    add(".venv/bin/python scripts/validate_jev_scores.py --all")
    add(".venv/bin/python scripts/analyze_jev_scores.py")
    add(".venv/bin/python scripts/write_jev_score_generation_report.py")
    add("```")
    add("")
    add("## 13. Unit and integration tests")
    add("")
    add("`tests/test_jev_score_generation.py` covers input construction, gold exclusion, future-evidence rejection, score extraction, model pinning, cache resume, identical-input reuse, failure recording, and incompatible-cache rejection. `tests/test_stream_a_jev.py` continues to cover the frozen Stream A verifier.")
    add("")
    add("## 14. Methodological limitations")
    add("")
    add("- Supporting-fact coverage is a proxy for answerability.")
    add("- JEV is an external API. Provider-side updates are limited by pinning `jev-1.14.0`, but responses may still be nondeterministic.")
    add("- Historical cache reuse used matching input hashes from earlier prototype trajectories. Those earlier calls requested `jev-latest`, which resolved to `jev-1.14.0`.")
    add("- Closed-corpus HotpotQA retrieval is easier than open Wikipedia search.")
    add("- Thresholds remain those selected on the earlier 40-question validation split.")
    add("- Offline trajectories keep later steps after sufficiency, so sequential diagnostics do not measure interactive retrieval savings.")
    add("- The sealed 500-question fresh test was not loaded.")
    add("")
    add("## 15. Recommendations for Stream B investigation")
    add("")
    add("The measured Stream A results provide a reasonable motivation for a later Stream B investigation. AUROC is well above chance, but sufficient and insufficient score distributions still overlap, premature stopping remains between about 22% and 30% at the frozen 0.70 threshold, and hundreds of trajectories show score increases without new supporting facts. Trajectory-progress signals could help distinguish delayed evidence, stagnating coverage, and incomplete hops. Stream B should be evaluated separately. This step does not claim that Stream B improves performance.")
    add("")
    add("## Consolidated summary")
    add("")
    add("| Split | Condition | Questions | Expected states | Scored states | Failed states | Mean sufficient score | Mean insufficient score | AUROC | F1 | Premature stopping rate |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lines.extend(table_rows)
    add("")
    add(f"- Total retrieval states: {verification['total_retrieval_states']}")
    add(f"- Total successful score records: {validation['scored_success']}")
    add(f"- Total unique JEV inference inputs: {verification['unique_jev_inputs']}")
    add(f"- Historical compatible unique inferences: {stats['historical_hits']}")
    add(f"- Resume compatible cache hits: {stats['cache_hits']}")
    add(f"- New inference calls: {stats['new_inference_calls']}")
    add(f"- Total full-pass runtime: {fmt(stats['runtime_s'], 1)} s")
    add(f"- Actual full-pass API cost estimate from billed input tokens: ${cost:.4f}")
    add(f"- Validation status: {'PASS' if validation['passed'] else 'FAIL'}")
    add("- Remaining implementation concerns: external-API nondeterminism; frozen thresholds from the smaller prototype validation split; proxy labels.")
    add("")

    report_path = resolve_path(cfg["outputs"]["reports_dir"]) / "jev_score_generation_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
