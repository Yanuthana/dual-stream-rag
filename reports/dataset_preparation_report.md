# Dataset preparation and validation report

Expanded HotpotQA distractor splits for the final study. Counts below were calculated from the written files and from the cached official source. They are not estimates.

## 1. Existing dataset audit

The saved 100-question prototype and the 200-question prototype files still match the hashes recorded before this step.

| Dataset | Questions | Split | Official partition | Role in later experiments |
|---|---:|---|---|---|
| `data/hotpot_n100_seed42.gold.json` | 100 | 60 train / 20 validation / 20 test | validation | Prototype training, threshold selection, prototype test, Stream A comparison, Nano-JEV, qualitative review |
| `data/hotpot_n200_seed42.gold.json` | 200 | 100 train / 40 validation / 60 test | validation | JEV controller training, JEV threshold selection, JEV test evaluation |

Previously exposed questions: **200**. Previously reserved but unused: **0**.

The 60-question prototype test of the 200-question split is not an untouched test. `scripts/run_jev_evaluation.py` generated its trajectories and wrote controller metrics for it. The 20-question test inside the original 100 was later placed in the 200-question training split. Those 80 questions are quarantined rather than reused.

## 2. Sampling methodology

Reused questions keep their historical order: the original 60 prototype training questions, then the original 20 prototype validation questions followed by the 40-question JEV validation set. Newly sampled development questions are a random.Random(seed) shuffle of eligible official-training questions, walking that shuffle first for the remaining training quota and then for the remaining validation quota. The fresh test is an independent random.Random(seed) shuffle of eligible official-validation questions. Eligibility requires a non-empty question and answer, at least two supporting facts, resolvable sentence indices, and a bridge or comparison type. Exact normalised question text and token Jaccard at or above the configured threshold are rejected. No JEV score, controller prediction, or previous metric is read.

The original 60 training questions are reused in training. The original 20 validation questions and the 40 JEV validation questions are reused in validation. The 20 original test questions and the 60 JEV test questions are quarantined: they are not copied into training, validation, or the fresh test. Reused questions come from the official validation partition; that exception is stored on each row as original_partition.

Categories were not rebalanced. A simple random sample keeps the official training mix of bridge and comparison questions, and the official easy/medium/hard mix, in expectation. The fresh test keeps the official validation mix. The validation copy of this revision stores every question as level `hard`; that value is preserved and is not used as a real difficulty distribution.

Seed: `42`. Near-duplicate token Jaccard threshold: `0.92`.

## 3. Final dataset sizes

| Split | Questions | Reused | Newly sampled |
|---|---:|---:|---:|
| Training | 1000 | 60 | 940 |
| Validation | 300 | 60 | 240 |
| Fresh test | 500 | 0 | 500 |
| Total | 1800 | 120 | 1680 |

## 4. Original versus expanded dataset

| | 100-question prototype | 200-question prototype | Expanded dataset |
|---|---:|---:|---:|
| Questions | 100 | 200 | 1800 |
| Train / validation / test | 60 / 20 / 20 | 100 / 40 / 60 | 1000 / 300 / 500 |
| Official partition of every question | validation | validation | new development from train; reused rows and fresh test from validation |
| Questions reused from the prototypes | — | the original 100 became its training set | 120 non-test development questions |

## 5. Question type and difficulty

Official training population (90447 questions): types {'comparison': 17456, 'bridge': 72991}, levels {'medium': 56814, 'hard': 15661, 'easy': 17972}.

Official validation population (7405 questions): types {'comparison': 1487, 'bridge': 5918}, levels {'hard': 7405}.

| Split | Bridge | Comparison | Easy | Medium | Hard | Avg context documents | Avg supporting facts |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 794 | 206 | 170 | 596 | 234 | 9.956 | 2.383 |
| validation | 237 | 63 | 42 | 154 | 104 | 9.953 | 2.413 |
| test | 409 | 91 | 0 | 0 | 500 | 9.886 | 2.392 |

## 6. Previously exposed question audit

Registry size: **200**.
Reused in training: **60**.
Reused in validation: **60**.
Quarantined and not assigned to any new split: **80**.
Previously exposed questions excluded from the fresh test: **200**.

Artifact scan files: 127. Extra HotpotQA ids outside the registry: 0. Id-shaped strings that are not HotpotQA ids: 0.

## 7. Data leakage verification

Cross-split id overlap: **0**.
Cross-split exact normalised question overlap: **0**.
Previously exposed ids in the fresh test: **0**.
Quarantined ids in training or validation: **0**.
Fresh-test overlap with Nano-JEV calibration or in-distribution test: **0**.
New development questions that also fall in Nano-JEV's published 6,000-question training subset: **79**.
Highest cross-split token Jaccard: **0.5625**.
Cross-split pairs at or above 0.80: **0**.
Cross-split pairs at or above 0.92: **0**.

TypeSafe JEV's pretraining questions cannot be listed from this repository. The fresh test is therefore not certified free of that external corpus.

## 8. Dataset validation

| Verification check | Expected result | Actual result | Status |
|---|---|---|---|
| Duplicate ids within a split | 0 | 0 | PASS |
| Written file hashes match the manifest | Yes | Yes | PASS |
| Training questions | 1000 | 1000 | PASS |
| Validation questions | 300 | 300 | PASS |
| Fresh test questions | 500 | 500 | PASS |
| Cross-split ID overlap | 0 | 0 | PASS |
| Cross-split exact question duplication | 0 | 0 | PASS |
| Previously exposed questions in fresh test | 0 | 0 | PASS |
| Invalid supporting fact references | 0 | 0 | PASS |
| Reproducible sampling | Yes | Yes | PASS |
| Original prototype preserved | Yes | Yes | PASS |
| Sealed test load refused | Yes | Yes | PASS |
| Missing question, answer, or context | 0 | 0 | PASS |
| Quarantined test questions in development | 0 | 0 | PASS |
| Nano-JEV calib/test ids in fresh test | 0 | 0 | PASS |
| Cross-split near-duplicates at Jaccard 0.92 | 0 | 0 | PASS |
| Registry matches a fresh audit | Yes | Yes | PASS |

Invalid or duplicate source rows are counted in the manifest under `population.train_drop_reasons` and `population.validation_drop_reasons`. Near-duplicate rejections during sampling: {'train': 0, 'validation': 0, 'test': 0}. Exact-text rejections during sampling: {'train': 0, 'validation': 0, 'test': 0}.

## 9. Created or modified files

- `src/dataset_expansion.py`
- `src/data_loader.py` (sealed-path guard only)
- `scripts/prepare_expanded_dataset.py`
- `scripts/validate_expanded_dataset.py`
- `tests/test_expanded_dataset.py`
- `data/expanded/preparation_config.yaml`
- `data/expanded/exposed_question_registry.json`
- `data/expanded/split_manifest.json`
- `data/expanded/train.json`
- `data/expanded/validation.json`
- `data/expanded/sealed/fresh_test.json`
- `data/expanded/sealed/SEALED`
- `reports/dataset_preparation_report.md`

The original prototype files were not rewritten. Their sha256 values still match the pre-step record.

## 10. Reproduction

```bash
python scripts/prepare_expanded_dataset.py --config data/expanded/preparation_config.yaml
python scripts/validate_expanded_dataset.py --config data/expanded/preparation_config.yaml
```

Source: `hotpotqa/hotpot_qa`, subset `distractor`, revision `1908d6afbbead072334abe2965f91bd2709910ab`. The preparation script reads the local Hugging Face arrow cache. Restore that cache with:

```bash
python -c "from datasets import load_dataset; load_dataset('hotpotqa/hotpot_qa', 'distractor')"
```

Sampling seed `42` uses `random.Random.shuffle`. Nano-JEV's published split uses `numpy.random.default_rng(0).permutation`, the same permutation as `datasets.Dataset.shuffle(seed=0)`.

## 11. Known limitations

- TypeSafe JEV (jev-latest / jev-1.14) is an external API model. This repository does not contain its training corpus, so absence of those questions from the fresh test cannot be guaranteed.
- Nano-JEV v1.0 was not fine-tuned here. Its published training subset of 6,000 official-training questions was not used as a sampling filter. The overlap count is reported. Its 500 calibration and 500 in-distribution validation questions are excluded from the fresh test.
- No experiment in this repository is named as a separate confirmation set. The JEV evaluation that scored the 60-question prototype test is the completed held-out confirmation run, and those questions are quarantined.
- Sentence-level Stream A comparison used the original 100 questions. There is no separate sentence-selection id list.
- The 200-question prototype reserved 40 validation and 60 test questions, and both groups were later used. No named reserved-but-unused question list remains.
- Hugging Face distractor validation revision 1908d6af stores level='hard' for all 7,405 questions. Difficulty labels on reused and fresh-test questions are preserved as stored and are not informative.
