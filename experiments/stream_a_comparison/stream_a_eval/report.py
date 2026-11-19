"""Write the human-readable Stream A comparison report from saved metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report(output_dir: Path) -> Path:
    config = _read_json(output_dir / "experiment_config.json")
    metrics = _read_json(output_dir / "comparison_metrics.json")
    manual_path = output_dir / "manual_semantic_review.csv"
    lines: list[str] = []
    official = bool(config.get("results_are_official"))
    title = "Stream A evidence-sufficiency comparison"
    if not official:
        title += " (smoke test — not the official result)"
    lines.append(f"# {title}")
    lines.append("")
    lines.append("## 1. Objective")
    lines.append("")
    lines.append(
        "Compare three lightweight Stream A methods on the same cached HotpotQA "
        "BM25 trajectories: MiniLM cosine similarity, DeBERTa NLI, and "
        "Qwen2.5-0.5B-Instruct. The question is which method best identifies "
        "incomplete and complete multi-hop evidence. Stream B and the logistic "
        "regression stopping controller are not part of this comparison."
    )
    lines.append("")
    lines.append("## 2. Existing PoC limitation")
    lines.append("")
    lines.append(
        "The current Stream A score encodes the question and the accumulated "
        "evidence with `sentence-transformers/all-MiniLM-L6-v2`, takes cosine "
        "similarity, and maps it from [-1, 1] to [0, 1]. That number measures "
        "topical similarity. Evidence can be topically close and still miss a "
        "hop, so a high score is not evidence sufficiency."
    )
    lines.append("")
    lines.append("## 3. Candidate models")
    lines.append("")
    lines.append(
        "- **MiniLM baseline.** Uncached call to the existing cosine "
        "implementation. The gold answer is not an input."
    )
    lines.append(
        "- **DeBERTa oracle NLI.** `cross-encoder/nli-deberta-v3-small` scores "
        "whether the evidence entails a declarative hypothesis built from the "
        "gold answer. This run is oracle-answer-conditioned. It is not a "
        "deployment result, because a real stopper does not know the answer."
    )
    lines.append(
        "- **DeBERTa non-oracle NLI.** The same model scores hypotheses built "
        "from up to four answer spans taken out of the retrieved evidence. "
        "The decision score is the maximum entailment probability. The gold "
        "answer is not an input. Entailment is not treated as a calibrated "
        "sufficiency probability; a validation threshold turns it into a label."
    )
    lines.append(
        "- **Qwen2.5-0.5B-Instruct.** Categorical labels SUFFICIENT, "
        "INSUFFICIENT, and UNCERTAIN, from the question and the evidence only. "
        "Outputs that are not a valid label are recorded as invalid and are "
        "not treated as SUFFICIENT."
    )
    lines.append("")
    lines.append("## 4. Dataset preparation")
    lines.append("")
    data = config.get("dataset", {})
    lines.append(
        f"Dataset file: `{data.get('path')}` (sha256 `{data.get('sha256')}`). "
        f"{data.get('description')}"
    )
    lines.append("")
    dist = config.get("class_distribution", {})
    lines.append(
        "Coverage labels come from HotpotQA supporting-fact annotations: "
        "SUFFICIENT means every annotated supporting sentence is in the "
        "accumulated evidence, and INSUFFICIENT means at least one is missing. "
        "These labels are a proxy, not semantic answerability and not answer "
        "correctness. The original class counts are reported without resampling."
    )
    lines.append("")
    lines.append(f"Class distribution: `{json.dumps(dist)}`.")
    lines.append("")
    lines.append(
        f"Questions with an unsupported oracle hypothesis: "
        f"{config.get('unsupported_oracle_question_ids')}."
    )
    lines.append("")
    lines.append(
        f"Evidence states whose supporting sentence is outside the shared "
        f"{config.get('evidence_char_limit')}-character prefix: "
        f"{dist.get('n_truncation_hides_support')}."
    )
    lines.append("")
    lines.append("## 5. Evaluation methodology")
    lines.append("")
    retrieval = config.get("retrieval", {})
    lines.append(
        f"Retrieval is the cached normal-condition BM25 trajectory "
        f"(`{retrieval.get('trajectory_path')}`): top {retrieval.get('top_k')} "
        f"unseen sentences per step, at most {retrieval.get('max_loops')} steps, "
        f"follow-up strategy `{retrieval.get('followup_strategy')}`. "
        "The same states are scored for every model. Retrieval was not rerun."
    )
    lines.append("")
    lines.append(
        "Splits are by question id. Thresholds for MiniLM and both DeBERTa "
        "runs are chosen on the validation split only, by maximising "
        "SUFFICIENT-class F1 among cutoffs whose validation false-sufficient "
        "rate is at most "
        f"{config.get('false_sufficient_rate_cap')}. "
        "If no cutoff meets the cap, the minimum false-sufficient rate is used. "
        "Qwen has no numeric threshold. The test split is not used to choose "
        "thresholds. UNCERTAIN and invalid Qwen outputs map to CONTINUE in the "
        "stop/continue view and stay distinct in the categorical view."
    )
    lines.append("")
    lines.append(
        "False-sufficient rate = (insufficient states predicted SUFFICIENT) / "
        "(all insufficient states). MiniLM latencies are uncached. DeBERTa "
        "non-oracle latency includes every candidate forward pass used for that "
        "state. Model load time is reported separately from per-state latency."
    )
    lines.append("")
    thresholds = config.get("thresholds", {})
    lines.append(f"Chosen thresholds: `{json.dumps(thresholds)}`.")
    lines.append("")
    lines.append("## 6. Quantitative results")
    lines.append("")
    if not official:
        lines.append(
            "This file is a smoke test. Do not use these numbers as the "
            "controlled comparison."
        )
        lines.append("")
    lines.append(
        "Primary table: held-out test states, stop/continue view "
        "(only an explicit SUFFICIENT prediction is STOP). "
        "Oracle NLI is shown for diagnosis and is not a deployment score."
    )
    lines.append("")
    lines.extend(_metric_table(metrics, "test_stop_continue"))
    lines.append("")
    lines.append(
        "Same states as the oracle hypotheses (questions whose gold answer "
        "could be turned into a declarative sentence). MiniLM and Qwen numbers "
        "in this table are restricted to those states."
    )
    lines.append("")
    lines.extend(_metric_table(metrics, "test_oracle_subset_stop_continue"))
    lines.append("")
    lines.append(
        "Deployment models on the states that MiniLM, non-oracle DeBERTa, and "
        "Qwen all scored."
    )
    lines.append("")
    lines.extend(_metric_table(metrics, "test_shared_deployment_subset_stop_continue"))
    lines.append("")
    lines.append(
        "Qwen categorical view on the test split. UNCERTAIN is not counted as "
        "a correct INSUFFICIENT prediction and is not counted as SUFFICIENT."
    )
    lines.append("")
    lines.extend(_metric_table(metrics, "test_categorical"))
    lines.append("")
    if any(row.get("evaluation_mode") == "train_plus_test_frozen_threshold_stop_continue" for row in metrics):
        lines.append(
            "Stability check: training and test questions together, with the "
            "threshold frozen on validation. Validation questions are excluded, "
            "so this slice was not used to pick the cutoff. Steps from the same "
            "question are dependent, and the training questions were not used "
            "to fit these Stream A models (they are not trained here)."
        )
        lines.append("")
        lines.extend(_metric_table(metrics, "train_plus_test_frozen_threshold_stop_continue"))
        lines.append("")
    lines.append("## 7. Latency and memory")
    lines.append("")
    lines.append(
        "Latency is wall time per evidence state after the model is loaded, "
        "on the test stop/continue rows that the model actually scored. "
        "Peak memory is process RSS during that model's stage. The increase "
        "over RSS before the load is the more comparable model cost, because "
        "the Python process has a baseline. No GPU was required; CUDA is used "
        "only when `torch.cuda.is_available()` is true."
    )
    lines.append("")
    lines.extend(_latency_table(metrics, "test_stop_continue"))
    lines.append("")
    hardware = config.get("hardware", {})
    lines.append(f"Hardware: `{json.dumps(hardware)}`.")
    lines.append("")
    lines.append(f"Stage metadata: `{json.dumps(config.get('stages', {}), default=str)}`.")
    lines.append("")
    lines.append("## 8. Error analysis")
    lines.append("")
    counts = config.get("error_category_counts", {})
    lines.append(f"Test-split error counts by category: `{json.dumps(counts)}`.")
    lines.append("")
    lines.append(
        "False sufficient means the model said SUFFICIENT while at least one "
        "annotated supporting fact was still missing. That is the failure that "
        "would stop retrieval early. MiniLM high-similarity rows are incomplete "
        "states whose normalised cosine is at least "
        f"{config.get('high_similarity_score')}, whether or not the validation "
        "threshold also fired. NLI rows include an entailment probability of "
        "at least 0.5 on incomplete evidence, a thresholded mistake, or an "
        "unsupported hypothesis. Qwen rows include wrong labels and invalid text."
    )
    lines.append("")
    for sample in config.get("error_samples", []):
        lines.append(
            f"- **{sample['model']} / {sample['category']}** "
            f"(`{sample['question_id']}` step {sample['retrieval_step']}). "
            f"Question: {sample['question']} "
            f"Expected {sample['ground_truth_coverage_label']}, "
            f"predicted {sample['predicted_label'] or 'invalid'}. "
            f"{sample['explanation']}"
        )
    if not config.get("error_samples"):
        lines.append("No error samples were recorded.")
    lines.append("")
    lines.append("### Manual semantic review")
    lines.append("")
    if manual_path.exists():
        lines.append(
            "A separate manual label asks whether the retrieved text is actually "
            "enough to answer the question, which can disagree with supporting-fact "
            "coverage. Those judgments are in `manual_semantic_review.csv` and are "
            "not used as the official metric."
        )
        lines.append("")
        lines.extend(_manual_lines(manual_path))
    else:
        lines.append(
            "No manual semantic-sufficiency review file was present when this "
            "report was generated."
        )
    lines.append("")
    lines.append("## 9. Limitations and threats to validity")
    lines.append("")
    for item in _limitations(config):
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 10. Recommended Stream A model")
    lines.append("")
    lines.append(config.get("recommendation_text") or "Recommendation was not computed.")
    lines.append("")
    lines.append("### Integration plan")
    lines.append("")
    lines.append(config.get("integration_text") or "Integration plan was not computed.")
    lines.append("")
    lines.append("This experiment does not modify Stream B or the production classifier.")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    for command in config.get("reproduction_commands", []):
        lines.append(f"```bash\n{command}\n```")
        lines.append("")
    path = output_dir / "stream_a_comparison_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _limitations(config: dict[str, Any]) -> list[str]:
    n_test = config.get("n_test_questions")
    return [
        "Supporting-fact coverage is not semantic sufficiency. A state can "
        "contain every annotated sentence and still be awkward to answer, or "
        "can be answerable from a partial chain the annotators did not mark.",
        "The corpus is a 100-question HotpotQA distractor sample with a closed "
        "per-question BM25 index. Results do not transfer automatically to "
        "open Wikipedia retrieval.",
        f"The official test split has {n_test} questions. Steps from the same "
        "question are correlated. Bootstrap intervals resample whole questions.",
        "Oracle NLI sees the gold answer inside the hypothesis. A high oracle "
        "score does not mean DeBERTa can judge sufficiency when the answer is unknown.",
        "Non-oracle NLI takes the best entailment among a few evidence spans. "
        "It can assign a high score to a wrong candidate, and it can miss the "
        "true answer when that span is not among the four candidates.",
        "DeBERTa was trained on single-sentence NLI, not multi-hop sufficiency. "
        "The hypothesis converter failed on the question ids listed above; "
        "those states are excluded from the NLI metrics rather than filled in.",
        "Qwen's label is not a probability. Invalid outputs are excluded from "
        "the SUFFICIENT class but still count as not-stop in the binary view.",
        "All models see the first 2048 characters of the accumulated evidence, "
        "matching the current MiniLM truncation. A supporting sentence past "
        "that prefix is invisible to every model while the coverage label still "
        "uses the full text. Those states are counted in the config.",
        "Latency is batch size 1 on the machine recorded below. A batched "
        "MiniLM deployment would be faster than the unbatched timing used here "
        "for a fair per-state comparison. Production MiniLM cache hits were "
        "not used.",
        "No answer-generation metric is reported. Evidence coverage and answer "
        "exact match are different outcomes.",
    ]


def _metric_table(metrics: list[dict[str, Any]], mode: str) -> list[str]:
    rows = [row for row in metrics if row.get("evaluation_mode") == mode]
    if not rows:
        return [f"No rows for `{mode}`."]
    header = (
        "| Model | N | Suff. P | Suff. R | Suff. F1 | Insuff. F1 | Macro F1 | "
        "False-suff. rate | FSR 95% bootstrap |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---|"
    body = [header, rule]
    for row in rows:
        body.append(
            "| {model} | {n} | {sp} | {sr} | {sf} | {inf1} | {mac} | {fsr} | {boot} |".format(
                model=row["model"],
                n=row.get("total_examples"),
                sp=_fmt(row.get("sufficient_precision")),
                sr=_fmt(row.get("sufficient_recall")),
                sf=_fmt(row.get("sufficient_f1")),
                inf1=_fmt(row.get("insufficient_f1")),
                mac=_fmt(row.get("macro_f1")),
                fsr=_fmt(row.get("false_sufficient_rate")),
                boot=_interval(row),
            )
        )
    return body


def _latency_table(metrics: list[dict[str, Any]], mode: str) -> list[str]:
    rows = [row for row in metrics if row.get("evaluation_mode") == mode]
    if not rows:
        return ["No latency rows."]
    header = (
        "| Model | Mean ms | Median ms | P95 ms | Peak RSS MB | RSS increase MB | "
        "Params | Invalid rate | Load s |"
    )
    rule = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    body = [header, rule]
    for row in rows:
        body.append(
            "| {model} | {mean} | {med} | {p95} | {peak} | {inc} | {params} | {inv} | {load} |".format(
                model=row["model"],
                mean=_fmt(row.get("mean_latency_ms"), 1),
                med=_fmt(row.get("median_latency_ms"), 1),
                p95=_fmt(row.get("p95_latency_ms"), 1),
                peak=_fmt(row.get("peak_memory_mb"), 1),
                inc=_fmt(row.get("memory_increase_mb"), 1),
                params=row.get("parameter_count"),
                inv=_fmt(row.get("invalid_output_rate")),
                load=_fmt(row.get("load_time_s"), 1),
            )
        )
    return body


def _manual_lines(path: Path) -> list[str]:
    import csv

    lines = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            lines.append(
                f"- `{row.get('question_id')}` step {row.get('retrieval_step')}: "
                f"coverage {row.get('coverage_label')}, manual semantic label "
                f"{row.get('manual_semantic_label')}. {row.get('rationale')}"
            )
    return lines or ["The manual review file was empty."]


def _interval(row: dict[str, Any]) -> str:
    low = row.get("false_sufficient_rate_bootstrap_low")
    high = row.get("false_sufficient_rate_bootstrap_high")
    if low is None or high is None:
        return ""
    return f"[{_fmt(low)}, {_fmt(high)}]"


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def recommendation_from_metrics(metrics: list[dict[str, Any]]) -> tuple[str, str, str]:
    """Pick a deployment candidate from the test stop/continue rows.

    Oracle NLI is ineligible because it uses the gold answer. A model that
    never predicts SUFFICIENT has a false-sufficient rate of zero by refusing
    to stop; it is reported as degenerate rather than selected.
    """
    rows = [
        row for row in metrics
        if row.get("evaluation_mode") == "test_stop_continue"
        and row.get("model") != "deberta_oracle"
    ]
    if not rows:
        return (
            "none",
            "No eligible test metrics were available, so no Stream A model is recommended.",
            "Do not change the production MiniLM feature until a complete comparison exists.",
        )
    viable = [row for row in rows if (row.get("sufficient_recall") or 0) >= 0.15]
    degenerate = [row["model"] for row in rows if row not in viable]
    if not viable:
        text = (
            "No non-oracle model reached 15% recall on truly sufficient test "
            "states. A false-sufficient rate near zero in that situation means "
            "the model almost never predicts SUFFICIENT, so it is not selected. "
            f"Models under that floor: {degenerate}. Keep the current MiniLM "
            "feature rather than treating abstention as a win."
        )
        return "minilm", text, _integration_text("minilm")
    pool = viable
    pool = sorted(
        pool,
        key=lambda row: (
            row.get("false_sufficient_rate") if row.get("false_sufficient_rate") is not None else 1.0,
            -(row.get("sufficient_f1") or 0.0),
            row.get("mean_latency_ms") or 1e18,
        ),
    )
    best = pool[0]
    runner_up = pool[1] if len(pool) > 1 else None
    name = best["model"]
    parts = [
        f"Deployment recommendation: `{name}`.",
        "Oracle-answer-conditioned DeBERTa is excluded because it uses the gold answer.",
    ]
    if degenerate:
        parts.append(
            "These models predicted SUFFICIENT on fewer than 15% of truly sufficient "
            f"test states, so their false-sufficient rate is not a useful win: {degenerate}."
        )
    parts.append(
        f"`{name}` has test false-sufficient rate {_num(best.get('false_sufficient_rate'))}, "
        f"SUFFICIENT F1 {_num(best.get('sufficient_f1'))}, "
        f"mean latency {_num(best.get('mean_latency_ms'))} ms, "
        f"and peak RSS {_num(best.get('peak_memory_mb'))} MB."
    )
    if runner_up is not None:
        parts.append(
            f"The next eligible model is `{runner_up['model']}` with false-sufficient "
            f"rate {_num(runner_up.get('false_sufficient_rate'))} and SUFFICIENT F1 "
            f"{_num(runner_up.get('sufficient_f1'))}."
        )
        if _intervals_overlap(best, runner_up):
            parts.append(
                "The question-level bootstrap intervals for false-sufficient rate "
                "overlap, so this ranking is a point-estimate preference on a small "
                "test split, not a settled difference."
            )
    parts.append(
        "The priority order is false-sufficient rate, then SUFFICIENT F1, then latency. "
        "Overall accuracy alone is not the selection rule."
    )
    integration = _integration_text(name)
    return name, " ".join(parts), integration


def _integration_text(model: str) -> str:
    common = (
        "Leave Stream B's features unchanged. Replace only the scalar that "
        "currently comes from MiniLM cosine, then refit the logistic regression "
        "and its validation threshold, because the new score is on a different "
        "scale. Do not feed gold answers or supporting-fact ids into the controller."
    )
    if model == "minilm":
        return (
            "Keep the existing MiniLM cosine feature. The comparison did not "
            "identify a non-oracle replacement with a clearly better "
            "false-sufficient rate at acceptable cost. " + common
        )
    if model == "deberta_non_oracle":
        return (
            "A later integration can score the accumulated evidence with "
            "DeBERTa against hypotheses built from evidence-only candidates, "
            "and pass the maximum entailment probability in place of the cosine "
            "score. That probability is still not a calibrated sufficiency "
            "probability. " + common
        )
    if model == "qwen":
        return (
            "A later integration can map Qwen's label to the Stream A slot as "
            "SUFFICIENT=1 and both INSUFFICIENT and UNCERTAIN=0. Invalid "
            "generations should also map to 0 so they continue retrieval. "
            "This mapping is a compatibility shim, not a probability. "
            + common
        )
    return common


def _intervals_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    a_low = left.get("false_sufficient_rate_bootstrap_low")
    a_high = left.get("false_sufficient_rate_bootstrap_high")
    b_low = right.get("false_sufficient_rate_bootstrap_low")
    b_high = right.get("false_sufficient_rate_bootstrap_high")
    if None in {a_low, a_high, b_low, b_high}:
        return False
    return a_low <= b_high and b_low <= a_high


def _num(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)
