"""GSM8K answer extraction and formatting. Pure Python: unit-tested locally."""

from __future__ import annotations

import re

MATH_INSTRUCTION = (
    "Solve the problem step by step. "
    'End your response with a final line of the form "The answer is: <number>".'
)

_ANSWER_RE = re.compile(r"answer is:?\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
_NUMBER_RE = re.compile(r"-?[\d,]*\.?\d+")
_CALC_ANNOTATION_RE = re.compile(r"<<[^>]*>>")


def math_prompt(question: str) -> str:
    return f"{question.strip()}\n\n{MATH_INSTRUCTION}"


def normalize_number(s: str | None) -> str | None:
    """'1,000.00' -> '1000', '-3.50' -> '-3.5'. Returns None if not a number."""
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    if x == int(x):
        return str(int(x))
    return repr(x)


def extract_answer(text: str, strict: bool) -> str | None:
    """Final numeric answer from a model response.

    strict=True only accepts the requested "The answer is: N" format (used to filter
    training data, so the model never learns from lucky formatting). strict=False falls
    back to the last number in the text (used for capability eval).
    """
    matches = _ANSWER_RE.findall(text)
    if matches:
        return normalize_number(matches[-1])
    if strict:
        return None
    numbers = _NUMBER_RE.findall(text)
    return normalize_number(numbers[-1]) if numbers else None


def gold_answer(answer_field: str) -> str:
    """GSM8K 'answer' field ends with '#### 72'."""
    return normalize_number(answer_field.split("####")[-1])


def is_correct(text: str, gold: str, strict: bool) -> bool:
    pred = extract_answer(text, strict=strict)
    return pred is not None and pred == gold


def format_gold_solution(answer_field: str) -> str:
    """Turn the human-written GSM8K solution into the same output format we ask the model for."""
    body, final = answer_field.split("####")
    body = _CALC_ANNOTATION_RE.sub("", body).strip()
    return f"{body}\nThe answer is: {normalize_number(final)}"
