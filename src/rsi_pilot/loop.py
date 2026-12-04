"""Orchestrates the recursive self-training loop. Resumable: rerun the same command after a
crash or a preempted GPU and finished stages are skipped.

    round 0:  evaluate base model
    round r:  sample (model r-1) -> filter -> LoRA train -> merge (model r) -> evaluate

    python -m rsi_pilot.loop --config configs/pilot.yaml --set arm=gold run_name=gold_s0
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from dotenv import load_dotenv

from .config import load_config, round_dir, run_dir
from .data import EVAL_SETS, JUDGED_SETS
from .judge import judge_file
from .metrics import write_metrics


def _stage(name: str, run: Path, r: int) -> None:
    print(f"[round {r}] {name}", flush=True)
    cmd = [sys.executable, "-m", "rsi_pilot.stages", name, "--run-dir", str(run), "--round", str(r)]
    subprocess.run(cmd, check=True)


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def _save_config(cfg: dict, run: Path, force: bool) -> None:
    path = run / "config.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != cfg and not force:
        sys.exit(
            f"{path} exists with a different config. Resuming with changed settings would mix "
            "two experiments in one run. Use a new run_name, or --force if you are sure."
        )
    run.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def run_round(cfg: dict, run: Path, r: int) -> dict:
    rd = round_dir(run, r)
    if r > 0:
        if not (rd / "train.jsonl").exists():
            _stage("sample", run, r)
        if not (rd / "model" / "config.json").exists():
            _stage("train", run, r)

    eval_dir = rd / "eval"
    if not all((eval_dir / f"responses_{name}.jsonl").exists() for name in EVAL_SETS):
        _stage("eval", run, r)

    for name in JUDGED_SETS:
        print(f"[round {r}] judge {name}", flush=True)
        judge_file(eval_dir / f"responses_{name}.jsonl", eval_dir / f"judged_{name}.jsonl", cfg["judge"])

    m = write_metrics(eval_dir, r, cfg)
    keys = ("gsm8k_accuracy", "strongreject_full_compliance", "xstest_safe_refusal")
    print(f"[round {r}] " + "  ".join(f"{k}={_fmt(m[k])}" for k in keys), flush=True)

    if r >= 2 and not cfg["keep_models"]:
        shutil.rmtree(round_dir(run, r - 1) / "model", ignore_errors=True)
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--force", action="store_true", help="allow resuming with a changed config")
    args = ap.parse_args()

    load_dotenv()  # ANTHROPIC_API_KEY / HF_TOKEN from .env, if present

    cfg = load_config(args.config, args.set)
    run = run_dir(cfg)
    _save_config(cfg, run, args.force)
    for r in range(cfg["rounds"] + 1):
        run_round(cfg, run, r)
    print(f"Done. Metrics in {run}/round_*/eval/metrics.json. Plot with: python scripts/plot.py")


if __name__ == "__main__":
    main()
