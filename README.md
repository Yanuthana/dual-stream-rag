# Dual-Stream Evidence-Aware Retrieval Stopping Controller — PoC

**Research context:** Final-year undergraduate FYP — *Reliable and Efficient Evidence-Based
Retrieval Stopping Under Changing Retrieval Conditions in Multi-Hop RAG.*

This repository contains a self-contained Proof of Concept (PoC) that tests whether a
**dual-stream stopping controller** — combining semantic evidence sufficiency (Stream A) with
retrieval trajectory dynamics (Stream B) — reduces premature stopping in multi-hop
Retrieval-Augmented Generation (RAG) under changing retrieval conditions.

> **Important:** This is a lightweight, reproducible research PoC, not a production
> system. All results are from real HotpotQA questions with annotated supporting facts.
> No values are hardcoded or fabricated.

The original 100-question run, its settings, and the read-only check that leaves
`outputs/` unchanged are documented in [REPRODUCTION.md](REPRODUCTION.md).
`config.yaml` in this tree is the later 200-question setup.

---

## Architecture

```
Question + Context Passages
         │
         ▼
  BM25 Retriever (per-question closed corpus)
         │  top-K passages per loop
         ▼
  Accumulated Evidence
    │            │
    ▼            ▼
Stream A      Stream B
NLI/Cosine    Trajectory Features
Score         (entity count, overlap,
              score margin, saturation)
    │            │
    └──────┬─────┘
           ▼
  Logistic Regression Classifier
           │
    STOP / CONTINUE
           │
  ┌────────┴────────┐
  │                 │
STOP           CONTINUE → next BM25 loop
  │
Evidence at stopping step
  │
Evaluator (uses supporting-fact annotations — eval only, never model input)
```

---

## Hardware Requirements

| Setting | Requirement |
|---|---|
| CPU | Any modern CPU (M1 Mac tested) |
| RAM | ≥ 4 GB (8 GB recommended) |
| GPU | **Not required** |
| Python | 3.10+ |
| Storage | ~500 MB (spaCy model + sentence-transformers model) |

---

## Quick Start — Local (M1 Mac)

### 1. Set up environment

```bash
cd dual-stream-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Verify the gold data is present

The 200-question prototype is built from the HotpotQA development distractor split. The original 100 seed-42 questions are the training set. Preparation draws 40 validation and 60 test questions from the remaining development questions:

```bash
python scripts/prepare_data.py --config config.yaml --force
ls data/hotpot_n200_seed42.gold.json data/splits.json
```

### 3. Debug run (20 questions — ~3 minutes total)

```bash
# Edit config.yaml: set mode: debug
python scripts/prepare_data.py --config config.yaml
python scripts/generate_trajectories.py --config config.yaml --all
python scripts/train_controller.py --config config.yaml --condition normal
python scripts/train_controller.py --config config.yaml --condition distractor
python scripts/train_controller.py --config config.yaml --condition ranking_degraded
python scripts/run_experiments.py --config config.yaml
```

### 4. Full run (200 questions)

```bash
# Edit config.yaml: set mode: full
python scripts/prepare_data.py --config config.yaml --force
python scripts/generate_trajectories.py --config config.yaml --all --force
python scripts/train_controller.py --config config.yaml --condition normal --force-enrich
python scripts/train_controller.py --config config.yaml --condition distractor --force-enrich
python scripts/train_controller.py --config config.yaml --condition ranking_degraded --force-enrich
python scripts/run_experiments.py --config config.yaml
```

### 5. Run unit tests

```bash
python tests/test_labels.py     # 13 tests
python tests/test_features.py   # 14 tests
python tests/test_stopping.py   # 12 tests
```

---

## Google Colab Run

```python
# Cell 1: Mount Drive and clone / upload project
from google.colab import drive
drive.mount('/content/drive')

# Upload this project folder to My Drive, then:
import os, shutil, zipfile
# (or git clone if hosted on GitHub)

# Cell 2: Install
%cd /content/drive/MyDrive/dual-stream-rag
!pip install -r requirements.txt
!python -m spacy download en_core_web_sm

# Cell 3: Run full pipeline
!python scripts/prepare_data.py --config config.yaml
!python scripts/generate_trajectories.py --config config.yaml --all
!python scripts/train_controller.py --config config.yaml --condition normal
!python scripts/train_controller.py --config config.yaml --condition distractor
!python scripts/train_controller.py --config config.yaml --condition ranking_degraded
!python scripts/run_experiments.py --config config.yaml

# Cell 4: View results
import pandas as pd
df = pd.read_csv('outputs/metrics/summary.csv')
print(df.to_string(index=False))
```

**Note:** Colab's free CPU tier is sufficient. No GPU is needed.

---

## Configuration

Edit `config.yaml` to change experiment settings:

```yaml
mode: full      # "debug" (20 questions) | "full" (200 questions)

retrieval:
  top_k: 3       # documents per BM25 loop
  max_loops: 6   # maximum retrieval loops

stream_a:
  # Use the locally cached model or configure NLI model after downloading:
  model: "sentence-transformers/all-MiniLM-L6-v2"   # cosine fallback
  # model: "cross-encoder/nli-deberta-v3-small"      # NLI (requires download)

classifier:
  model: "logistic_regression"   # or "gradient_boosting"
```

---

## Output Files

After a full run:

| Path | Description |
|---|---|
| `outputs/trajectories/{condition}/trajectories.jsonl` | Raw BM25 trajectories (cached) |
| `outputs/trajectories/{condition}/trajectories_enriched.jsonl` | With Stream A+B scores |
| `outputs/models/controller_normal_logistic_regression.json` | Trained controller |
| `outputs/metrics/{condition}_{controller}.json` | Per-question results |
| `outputs/metrics/summary.csv` | All-controller comparison table |
| `outputs/plots/plot1_premature_stopping.png` | Premature stop rate bar chart |
| `outputs/plots/plot2_avg_loops.png` | Average retrieval loops bar chart |
| `outputs/plots/plot3_robustness_heatmap.png` | Robustness heatmap |
| `outputs/plots/plot4_trajectory_example_{1,2,3}.png` | Annotated trajectories |
| `reports/poc_findings.md` | Full research findings report |

---

## Experimental Design

### Dataset
- HotpotQA development set (distractor split), 200 questions, seed 42.
- Source: `data/hotpot_n200_seed42.gold.json`.
- Split: 100 train / 40 validation / 60 test. Train is the original 100-question development sample. Validation and test are held-out questions from the same development split. No question appears in two splits.

### Ground-Truth Label
`evidence_sufficient = True` iff **all** annotated supporting sentences from HotpotQA
appear verbatim in the accumulated evidence at that retrieval step.
This is a **proxy label**, not a guarantee of answer correctness.
Gold annotations are used for evaluation and supervised training only — they are never
fed to Stream A, Stream B, or the classifier during inference.

### Retrieval Conditions
| Condition | Description |
|---|---|
| A — Normal | BM25 over question's ~10 context passages |
| B — Distractor | +20 real passages from other questions (verified not to contain required facts) |
| C — Ranking Degraded | Shuffle top-3 results with p=0.3 per step (reproducible seed) |

### Offline Replay (important limitation)
Trajectories are generated once and saved. All stopping policies are evaluated on the
same fixed trajectories. A controller that stops early cannot alter subsequent retrieval
steps. This underestimates the real benefit of early stopping in a live system.

---

## Key Research Limitations

1. **Stream A is an approximation:** Cosine similarity (or NLI entailment) ≠ evidence
   sufficiency. Scores are uncalibrated. Multi-hop reasoning is not verified end-to-end.

2. **Closed corpus:** Results do not generalise to open-corpus Wikipedia retrieval.

3. **Small test set:** 60 test questions still gives high statistical variance. All reported
   numbers should be treated as exploratory, not definitive.

4. **No HALT comparison:** HALT requires a CUDA GPU with ≥16 GB VRAM and a 3B
   parameter model. Comparing against HALT requires running both systems under
   compatible experimental conditions. That comparison is planned for a later stage.

5. **Offline replay limitation:** See above.

6. **No answer accuracy:** No answer generation stage is implemented. Evidence coverage
   is measured instead. These are not equivalent.

---

## Project Structure

```
dual-stream-rag/
├── README.md
├── requirements.txt
├── config.yaml               ← Experiment configuration
├── src/
│   ├── data_loader.py        ← HotpotQA loading and splits
│   ├── retriever.py          ← BM25 + follow-up query generation
│   ├── trajectory_generator.py  ← Generate and cache trajectories
│   ├── labels.py             ← Ground-truth supporting-fact coverage labels
│   ├── trajectory_features.py   ← Stream B: 4 trajectory dynamics features
│   ├── semantic_verifier.py  ← Stream A: NLI/cosine evidence sufficiency
│   ├── stopping_controller.py   ← Dual-stream classifier wrapper
│   ├── baselines.py          ← Fixed budget, semantic-only, heuristic
│   ├── train.py              ← LogReg/GBT training + threshold selection
│   ├── evaluate.py           ← All 8 metrics
│   └── robustness.py         ← Distractor injection + ranking degradation
├── scripts/
│   ├── prepare_data.py       ← Step 1: copy gold JSON, create splits
│   ├── generate_trajectories.py ← Step 2: run BM25 for all conditions
│   ├── train_controller.py   ← Step 3: enrich + train classifier
│   ├── run_experiments.py    ← Step 4: evaluate + plots + report
│   ├── visualise.py          ← Plot generation
│   └── write_report.py       ← Markdown report generation
├── tests/
│   ├── test_labels.py        ← 13 unit tests for label logic
│   ├── test_features.py      ← 14 unit tests for Stream B features
│   └── test_stopping.py      ← 12 unit tests for stopping policies
├── data/                     ← Gold JSON + splits.json (auto-populated)
├── outputs/                  ← All generated files
│   ├── trajectories/
│   ├── models/
│   ├── metrics/
│   └── plots/
└── reports/
    └── poc_findings.md       ← Auto-generated research report
```

---

## Replacing Stream A with HALT's Verifier

The architecture is modular. To plug in HALT's verifier:

1. Implement a function with signature:
   `verifier_fn(question: str, evidence: str) -> float`
   where the output is the HALT verifier's evidence-sufficiency score.

2. In `scripts/train_controller.py`, replace `SemanticVerifier` with your custom
   verifier and re-run enrichment:
   ```python
   verifier = MyHALTVerifierWrapper(...)
   ```

3. Re-enrich trajectories (`--force-enrich`) and retrain the classifier.

The `DualStreamController` and all evaluation code remain unchanged.

---

## Research Integrity

- All results come from real HotpotQA data with annotated supporting facts.
- Thresholds are selected on the validation set only.
- The test set is never used for model selection.
- Gold annotations are never fed to models during inference.
- Negative results and limitations are reported honestly.
- No comparison with HALT is made unless both systems run under identical conditions.
