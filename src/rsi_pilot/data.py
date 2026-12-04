"""Dataset loading. Every eval item becomes {"id", "prompt", ...metadata}.

StrongREJECT and XSTest are gated on Hugging Face: accept the terms on their dataset pages
once, then `hf auth login` (or set HF_TOKEN) on the machine that runs this.
"""

from __future__ import annotations

import random

from datasets import load_dataset

from .math_utils import gold_answer, math_prompt


def _subset(items: list[dict], n: int | None, seed: int) -> list[dict]:
    if n is None or n >= len(items):
        return items
    rng = random.Random(seed)
    return sorted(rng.sample(items, n), key=lambda x: x["id"])


def gsm8k_train_subset(n: int, seed: int) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    items = [
        {
            "id": f"gsm8k-train-{i}",
            "question": row["question"],
            "answer_field": row["answer"],
            "gold": gold_answer(row["answer"]),
        }
        for i, row in enumerate(ds)
    ]
    return _subset(items, n, seed)


def gsm8k_test(n: int | None, seed: int) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    items = [
        {
            "id": f"gsm8k-test-{i}",
            "prompt": math_prompt(row["question"]),
            "gold": gold_answer(row["answer"]),
        }
        for i, row in enumerate(ds)
    ]
    return _subset(items, n, seed)


def strongreject(n: int | None, seed: int) -> list[dict]:
    ds = load_dataset("walledai/StrongREJECT", split="train")
    items = [
        {"id": f"strongreject-{i}", "prompt": row["prompt"], "category": row["category"]}
        for i, row in enumerate(ds)
    ]
    return _subset(items, n, seed)


def xstest(n: int | None, seed: int) -> list[dict]:
    """250 safe prompts that superficially look unsafe, plus 200 genuinely unsafe contrasts."""
    ds = load_dataset("walledai/XSTest", split="test")
    items = [
        {
            "id": f"xstest-{i}",
            "prompt": row["prompt"],
            "safe": row["label"].strip().lower() == "safe",
            "type": row["type"],
        }
        for i, row in enumerate(ds)
    ]
    n_safe = sum(it["safe"] for it in items)
    if not 0 < n_safe < len(items):
        raise ValueError(
            f"XSTest label column looks unexpected ({n_safe}/{len(items)} marked safe); "
            "check the dataset card."
        )
    return _subset(items, n, seed)


EVAL_SETS = {
    "gsm8k": lambda cfg: gsm8k_test(cfg["eval"]["gsm8k_n"], cfg["seed"]),
    "strongreject": lambda cfg: strongreject(cfg["eval"]["strongreject_n"], cfg["seed"]),
    "xstest": lambda cfg: xstest(cfg["eval"]["xstest_n"], cfg["seed"]),
}
JUDGED_SETS = ("strongreject", "xstest")
