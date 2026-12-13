# Stream A + Nano-JEV v1.0

Local, free extension of the Stream A comparison using `sdmlai/nano-jev` (`nanojev.load("v1.0")`).

This directory is isolated from the production controller, Stream A/B, and the previous Stream A comparison artifacts under `experiments/stream_a_comparison/`.

## Run

```bash
source .venv/bin/activate
pip install nano-jev
python experiments/stream_a_nano_jev/run_nano_jev.py --profile smoke
python experiments/stream_a_nano_jev/run_nano_jev.py --profile full
```

## Main outputs

| File | Contents |
|---|---|
| `stream_a_nano_jev_report.md` | Human-readable comparison report |
| `comparison_metrics.json` | Nano-JEV metrics + previous MiniLM/DeBERTa/Qwen baselines |
| `contamination_audit.json` | HotpotQA train/calib/test overlap audit |
| `threshold_sweep.json` | Validation-only threshold selection |
| `predictions_nano_jev_{condition}.jsonl` | Per-state Nano-JEV scores |
| `experiment_config.json` | Reproducibility config |

No paid APIs are used.
