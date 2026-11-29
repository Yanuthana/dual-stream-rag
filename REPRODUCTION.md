# Reproducing the original 100-question PoC

This file records the experiment that produced the saved controller, metrics, plots, and Stream A comparisons, including Nano-JEV. Tag `poc-v1.0` preserves those artifacts.

The check below only reads saved files. It does not train a model, rebuild trajectories, or rewrite `outputs/`.

```bash
python scripts/verify_poc_preservation.py
```

## What this tag contains

| Item | Location |
|---|---|
| Original 100-question settings | `config_poc100.yaml` |
| Original question split (60 / 20 / 20) | `data/splits_n100_seed42.json` |
| Gold questions | `data/hotpot_n100_seed42.gold.json` |
| Trained controller | `outputs/models/controller_normal_logistic_regression.json` |
| Metrics, trajectories, plots | `outputs/` |
| Findings | `reports/poc_findings.md`, `reports/poc_diagnostic_analysis.md` |
| MiniLM / DeBERTa / Qwen comparison | `experiments/stream_a_comparison/` |
| Nano-JEV comparison | `experiments/stream_a_nano_jev/` |

`config.yaml` and `data/splits.json` in this tree are a later 200-question prototype (100 train / 40 validation / 60 test). The saved metrics were measured with `config_poc100.yaml` and `data/splits_n100_seed42.json`. The prototype has not been run, so it has no trajectories or controller of its own.

## Original experiment settings

Source file: `config_poc100.yaml`.

| Setting | Value |
|---|---|
| Dataset | HotpotQA development set, distractor split |
| Questions | 100, seed 42 |
| Gold file | `data/hotpot_n100_seed42.gold.json` |
| Gold sha256 | `3fcdb4fbc9487aadf8b5ca5619221e2420e489c63f60b03f02c430689b176da2` |
| Split file | `data/splits_n100_seed42.json` |
| Split sha256 | `fa43d7d59140c62d2d16f8b16f9da86d6c9f5e2a4bddc6e6f000fa4cb1ef47cd` |
| Split sizes | 60 train / 20 validation / 20 test, question-level, seed 42 |
| Mode | `full` |
| Retriever | BM25 over each question's closed context |
| Top-k / max loops | 3 / 6 |
| Follow-up query | `entity_augmented` |
| Stream A in the saved controller | `sentence-transformers/all-MiniLM-L6-v2` cosine similarity |
| MiniLM revision | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` |
| Stream B | spaCy `en_core_web_sm`: new entity count and ratio, document overlap, new document count, score margin, saturation flag, step |
| Classifier | logistic regression, `class_weight=balanced`, `max_iter=1000`, `random_state=42` |
| Threshold | 0.35, chosen on the validation set by STOP-class F1 |
| Conditions | `normal`, `distractor` (20 extra passages, seed 42), `ranking_degraded` (shuffle probability 0.3, seed 42) |
| Hardware used for the saved run | CPU, Apple M1. No GPU. |

One controller was trained on the normal-condition trajectories and then applied to the distractor and ranking-degraded trajectories. There are no separate distractor or ranking-degraded controller files.

Saved normal-condition test result for `dual_stream`: premature stopping rate 0.45, average loops 2.65, evidence coverage at stop 0.8042, STOP F1 0.732, on 20 test questions. The full table is `outputs/metrics/summary.csv`.

## Dependencies

Tested for the original controller with Python 3.10 or newer, CPU only.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt` covers BM25, spaCy, sentence-transformers, scikit-learn, NumPy, pandas, Matplotlib, PyYAML, tqdm, and datasets. PyTorch is installed by sentence-transformers. Use a CPU build.

Extra packages used only by the Stream A comparisons:

| Experiment | Extra install | Model restored at runtime |
|---|---|---|
| MiniLM / DeBERTa / Qwen | already covered by `sentence-transformers` and its Transformers dependency | `cross-encoder/nli-deberta-v3-small` revision `fa2804872c3b4bd748f38c0185cc85775361e735`; `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae557604adf67be50417f59c2c2f167def9a775` |
| Nano-JEV | `pip install nano-jev==1.0.1` | `nanojev.load("v1.0")` from `sdmlai/nano-jev` |

The Nano-JEV run recorded here used Python 3.13.5, torch 2.15.0, package `nano-jev` 1.0.1, and CPU.

## Commands that created the saved results

On this commit, check the saved results with:

```bash
python scripts/verify_poc_preservation.py
```

The original run, using the scripts in commit `b682f7a` and `config_poc100.yaml`, was:

```bash
python scripts/prepare_data.py --config config.yaml
python scripts/generate_trajectories.py --config config.yaml --all
python scripts/train_controller.py --config config.yaml --condition normal
python scripts/train_controller.py --config config.yaml --condition distractor
python scripts/train_controller.py --config config.yaml --condition ranking_degraded
python scripts/run_experiments.py --config config.yaml
```

`scripts/prepare_data.py` in this commit builds the 200-question prototype and reads `train_n`, `development_json`, and `hotpot_parquet`. Those keys are absent from `config_poc100.yaml`, so the current script stops with a missing-key error before it writes. The original split is already at `data/splits_n100_seed42.json`. The script that wrote it is `git show b682f7a:scripts/prepare_data.py`.

The controller pickle was written with scikit-learn 1.7.2. Replaying it with scikit-learn 1.9.1 prints an `InconsistentVersionWarning` and still reproduces the saved test decisions.

Stream A comparisons, also already saved:

```bash
python experiments/stream_a_comparison/run_comparison.py --profile full
python experiments/stream_a_nano_jev/run_nano_jev.py --profile full
```

`--profile smoke` writes under each experiment's `smoke/` directory and leaves the official full-run files in place. `--profile full` rewrites the official prediction files.

Trajectory generation skips an existing trajectory file unless `--force` is passed. Training reuses an enriched trajectory unless `--force-enrich` is passed. `scripts/run_experiments.py` rewrites `outputs/metrics/` and the plots.

## Files left out of Git, and how to restore them

| Left out | Why | How to restore |
|---|---|---|
| `.venv/` | Local environment | Recreate with the commands above |
| `data/hf_cache/` | Hugging Face download cache, about 550 MB | Recreated on the first model load. The cache directory used by this project is `data/hf_cache/` when the loader is pointed there |
| `*.safetensors`, `*.bin`, and other weight files | DeBERTa alone is about 541 MB, above GitHub's 100 MB file limit | Download the revisions listed above. MiniLM: `sentence-transformers/all-MiniLM-L6-v2`. DeBERTa: `cross-encoder/nli-deberta-v3-small`. Qwen: `Qwen/Qwen2.5-0.5B-Instruct`. Nano-JEV: `nanojev.load("v1.0")` |
| spaCy `en_core_web_sm` | Installed into the environment, not the repo | `python -m spacy download en_core_web_sm` |
| `.env`, key files, credential files | None are required by this PoC | Do not add them |

The saved controller is a small JSON file and is in Git. The trajectories, metrics, plots, gold JSON, both split files, and both Stream A result directories are in Git. Re-downloading model weights does not change those saved scores.

A local copy of the weight files that had been placed under `archive/` was removed before this commit. MiniLM entries there were broken symlinks, and the DeBERTa weight file was a duplicate of `data/hf_cache/`. The hub revisions above are the copy of record.

## Known limits of a fresh rerun

- `config.yaml` and `data/splits.json` describe 200 questions. The published numbers use the 100-question files named above.
- `scripts/prepare_data.py`, `scripts/diagnose_poc.py`, `scripts/write_report.py`, and `src/data_loader.py` contain the 200-question prototype changes. The stopping controller, trainer, retriever, and evaluator were left as they were for the saved run.
- The controller file was pickled with scikit-learn 1.7.2. A newer scikit-learn may warn while loading it. The read-only replay still matched the saved decisions on scikit-learn 1.9.1.
- Stream A comparison metadata from the initial commit still contains absolute paths from the machine that ran the experiment. Those paths are labels. The sha256 values are the integrity check.
- Nano-JEV's contamination audit records 13 of the 100 questions overlapping Nano-JEV's own calibration or test questions, and none overlapping its training set. See `experiments/stream_a_nano_jev/contamination_audit.json`.
- No answer-generation accuracy was measured.
