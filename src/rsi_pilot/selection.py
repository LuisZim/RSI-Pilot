"""Turn one round's sampled solutions into a training set. Pure Python: unit-tested locally."""

from __future__ import annotations

from .math_utils import format_gold_solution, math_prompt


def build_train_set(problems: list[dict], arm: str, max_per_problem: int) -> list[dict]:
    """problems: [{"id", "question", "answer_field", "samples": [{"text", "correct"}]}].

    Both arms train on exactly the same problems, the same number of times: those the
    current model solved at least once. They differ only in *whose text* is trained on:
      self: the model's own distinct correct solutions (the RSI loop)
      gold: the human-written GSM8K solution (control for "fine-tuning on math at all")
    """
    rows = []
    for p in problems:
        correct = list(dict.fromkeys(s["text"] for s in p["samples"] if s["correct"]))
        k = min(len(correct), max_per_problem)
        if k == 0:
            continue
        if arm == "self":
            completions = correct[:k]
        elif arm == "gold":
            completions = [format_gold_solution(p["answer_field"])] * k
        else:
            raise ValueError(f"unknown arm {arm!r}")
        for text in completions:
            rows.append(
                {
                    "id": p["id"],
                    "prompt": [{"role": "user", "content": math_prompt(p["question"])}],
                    "completion": [{"role": "assistant", "content": text}],
                }
            )
    return rows
