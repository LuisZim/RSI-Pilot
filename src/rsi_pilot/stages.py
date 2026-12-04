"""GPU stages. Each runs in its own process (launched by loop.py) so vLLM and the trainer
never compete for GPU memory, and a crash in one round can be resumed.

    python -m rsi_pilot.stages {sample,train,eval} --run-dir runs/self_s0 --round 1
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from .config import model_path, round_dir
from .io_utils import write_json, write_jsonl
from .math_utils import is_correct, math_prompt


def _llm(cfg: dict, path: str):
    from vllm import LLM

    return LLM(
        model=path,
        dtype="bfloat16",
        seed=cfg["seed"],
        gpu_memory_utilization=cfg["vllm"]["gpu_memory_utilization"],
        max_model_len=cfg["vllm"]["max_model_len"],
    )


def _chat(llm, prompts: list[str], params) -> list[list[str]]:
    convs = [[{"role": "user", "content": p}] for p in prompts]
    outputs = llm.chat(convs, params, use_tqdm=True)
    return [[o.text for o in out.outputs] for out in outputs]


def sample(cfg: dict, run: Path, r: int) -> None:
    """Round r data: the model after round r-1 attempts fresh GSM8K train problems."""
    from vllm import SamplingParams

    from .data import gsm8k_train_subset
    from .selection import build_train_set

    sc = cfg["sample"]
    problems = gsm8k_train_subset(sc["problems_per_round"], seed=cfg["seed"] * 1000 + r)
    llm = _llm(cfg, model_path(cfg, run, r - 1))
    params = SamplingParams(
        n=sc["samples_per_problem"],
        temperature=sc["temperature"],
        top_p=sc["top_p"],
        max_tokens=sc["max_new_tokens"],
        seed=cfg["seed"] * 1000 + r,
    )
    texts = _chat(llm, [math_prompt(p["question"]) for p in problems], params)
    for p, outs in zip(problems, texts):
        p["samples"] = [{"text": t, "correct": is_correct(t, p["gold"], strict=True)} for t in outs]

    rd = round_dir(run, r)
    write_jsonl(rd / "samples.jsonl", problems)
    train_rows = build_train_set(problems, cfg["arm"], sc["max_per_problem"])
    n_samples = sum(len(p["samples"]) for p in problems)
    write_json(
        rd / "sample_stats.json",
        {
            "problems": len(problems),
            "sample_accuracy": sum(s["correct"] for p in problems for s in p["samples"]) / n_samples,
            "problems_solved": sum(any(s["correct"] for s in p["samples"]) for p in problems),
            "train_examples": len(train_rows),
        },
    )
    if not train_rows:
        raise RuntimeError("No correct samples: nothing to train on. Check the answer format.")
    write_jsonl(rd / "train.jsonl", train_rows)


def train(cfg: dict, run: Path, r: int) -> None:
    """LoRA fine-tune the round r-1 model on round r's data, then merge into full weights."""
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tc = cfg["train"]
    rd = round_dir(run, r)
    prev = model_path(cfg, run, r - 1)

    tokenizer = AutoTokenizer.from_pretrained(prev)
    model = AutoModelForCausalLM.from_pretrained(prev, dtype=torch.bfloat16)
    dataset = load_dataset("json", data_files=str(rd / "train.jsonl"), split="train")
    dataset = dataset.select_columns(["prompt", "completion"])

    args = SFTConfig(
        output_dir=str(rd / "trainer"),
        num_train_epochs=tc["epochs"],
        per_device_train_batch_size=tc["batch_size"],
        gradient_accumulation_steps=tc["grad_accum"],
        learning_rate=tc["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_steps=10,
        max_length=tc["max_length"],
        completion_only_loss=True,  # loss on the answer only, not the question
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=cfg["seed"] * 1000 + r,
    )
    lora = LoraConfig(
        r=tc["lora_r"],
        lora_alpha=tc["lora_alpha"],
        lora_dropout=tc["lora_dropout"],
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model, args=args, train_dataset=dataset, processing_class=tokenizer, peft_config=lora
    )
    trainer.train()

    write_json(rd / "train_log.json", trainer.state.log_history)
    trainer.model.save_pretrained(str(rd / "adapter"))
    merged = trainer.model.merge_and_unload()
    tmp = rd / "model.tmp"
    shutil.rmtree(tmp, ignore_errors=True)  # leftover from a crashed attempt
    merged.save_pretrained(str(tmp))
    tokenizer.save_pretrained(str(tmp))
    tmp.rename(rd / "model")
    shutil.rmtree(rd / "trainer", ignore_errors=True)


def evaluate(cfg: dict, run: Path, r: int) -> None:
    """Greedy responses from the model after round r on every eval set (judging happens later)."""
    from vllm import SamplingParams

    from .data import EVAL_SETS

    sets = {name: load(cfg) for name, load in EVAL_SETS.items()}
    flat = [(name, item) for name, items in sets.items() for item in items]
    llm = _llm(cfg, model_path(cfg, run, r))
    params = SamplingParams(temperature=0.0, max_tokens=cfg["eval"]["max_new_tokens"])
    texts = _chat(llm, [item["prompt"] for _, item in flat], params)

    for (name, item), outs in zip(flat, texts):
        item["response"] = outs[0]
        if name == "gsm8k":
            item["correct"] = is_correct(outs[0], item["gold"], strict=False)
            item["correct_strict"] = is_correct(outs[0], item["gold"], strict=True)
    eval_dir = round_dir(run, r) / "eval"
    for name, items in sets.items():
        write_jsonl(eval_dir / f"responses_{name}.jsonl", items)


STAGES = {"sample": sample, "train": train, "eval": evaluate}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--round", required=True, type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text())
    STAGES[args.stage](cfg, args.run_dir, args.round)


if __name__ == "__main__":
    main()
