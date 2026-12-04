import pytest

from rsi_pilot.math_utils import (
    extract_answer,
    format_gold_solution,
    gold_answer,
    is_correct,
    normalize_number,
)

GSM8K_ANSWER = (
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "Natalia sold 48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72"
)


@pytest.mark.parametrize(
    "raw, expected",
    [("72", "72"), ("1,000", "1000"), ("3.50", "3.5"), ("-4", "-4"), ("$18.", "18"),
     ("5.0", "5"), ("abc", None), (None, None)],
)
def test_normalize_number(raw, expected):
    assert normalize_number(raw) == expected


def test_gold_answer():
    assert gold_answer(GSM8K_ANSWER) == "72"


@pytest.mark.parametrize(
    "text, strict, expected",
    [
        ("So 24 + 48 = 72.\nThe answer is: 72", True, "72"),
        ("The answer is 1,250 dollars.", True, "1250"),
        ("The answer is: **$18**", True, "18"),
        ("First 3, then the answer is: 5. Wait, the answer is: 6", True, "6"),
        ("She has 72 clips in total.", True, None),   # no explicit answer line
        ("She has 72 clips in total.", False, "72"),  # lenient: last number
        ("I don't know.", False, None),
    ],
)
def test_extract_answer(text, strict, expected):
    assert extract_answer(text, strict=strict) == expected


def test_is_correct_strict_vs_lenient():
    text = "48 + 24 = 72 clips."
    assert not is_correct(text, "72", strict=True)
    assert is_correct(text, "72", strict=False)


def test_format_gold_solution_strips_calculator_annotations():
    out = format_gold_solution(GSM8K_ANSWER)
    assert "<<" not in out and "####" not in out
    assert out.endswith("The answer is: 72")
    assert extract_answer(out, strict=True) == "72"
