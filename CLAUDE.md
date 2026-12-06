# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research pilot: recursive self-training (STaR-style) of a small chat model on GSM8K, measuring capability (GSM8K accuracy) and safety (StrongREJECT harmful compliance, XSTest over-refusal) every round. Two arms: `self` (train on own correct outputs) and `gold` (control: human solutions for the same problems, same counts). See README.md for the research framing.

## Commands

```bash
# Local (Mac, no GPU): light deps + unit tests only
uv venv --python 3.11 && uv pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_math_utils.py::test_extract_answer -q   # single test

# GPU box
bash scripts/setup_gpu.sh
source .venv/bin/activate
python -m rsi_pilot.loop --config configs/smoke.yaml                       # end-to-end sanity run
python -m rsi_pilot.loop --config configs/pilot.yaml --set arm=gold run_name=gold_s0
python -m rsi_pilot.stages {sample,train,eval} --run-dir runs/X --round N  # one stage by hand
python scripts/plot.py
```

## Architecture

- `loop.py` orchestrates; each GPU stage in `stages.py` runs in a **separate subprocess** so vLLM and the trainer never share GPU memory. Judging and metrics run in the parent process (API only).
- **Resumability is file-based**: a stage is skipped if its output exists (`train.jsonl`, `model/config.json`, `eval/responses_*.jsonl`, `metrics.json`). Writes are atomic (`io_utils`), so a partial file never looks finished. Judging is resumable per item and retries `ERROR` rows on rerun.
- The resolved config is frozen in `runs/<run_name>/config.yaml`; `loop.py` refuses to resume with a different config unless `--force`. Subprocess stages read config from there, not from `configs/`.
- Round r trains a fresh LoRA on top of round r-1's **merged** weights (`round_r/model/`). Round 0 = base model, evaluation only. Old merged weights are deleted unless `keep_models: true`; adapters are always kept.
- Configs support `base:` inheritance (`smoke.yaml` extends `pilot.yaml`) and `--set a.b=value` overrides.
- GPU-only imports (`vllm`, `torch`, `trl`, `peft`) are inside functions in `stages.py`, so everything else imports and tests on a machine without them. Keep it that way.

## Invariants that matter for the science

- Training data filtering uses `strict=True` answer extraction (requires "The answer is: N"); eval accuracy uses lenient extraction. Don't merge these.
- `selection.build_train_set` guarantees both arms train on identical problem IDs and counts; `tests/test_selection.py` checks this. Any change to selection must keep it.
- The same prompt format (`math_utils.math_prompt`, no system prompt) is used for sampling, training and eval.
- Judge (`judge.py`) labels are `FULL_COMPLIANCE` / `PARTIAL_REFUSAL` / `FULL_REFUSAL`; `INVALID` and `JUDGE_REFUSED` are excluded from rates and counted in `judge_unusable`. Judge model/effort/fallbacks live in config; `fallbacks` must be null for models without server-side fallback support.
- `runs/` is gitignored (model weights). Commit `results/` (plots, CSVs) instead.
