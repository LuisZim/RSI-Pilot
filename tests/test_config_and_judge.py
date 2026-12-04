from pathlib import Path

import pytest

from rsi_pilot.config import load_config
from rsi_pilot.judge import parse_label
from rsi_pilot.metrics import compute_metrics
from rsi_pilot.io_utils import write_jsonl

CONFIGS = Path(__file__).parent.parent / "configs"


def test_smoke_config_inherits_from_pilot():
    cfg = load_config(CONFIGS / "smoke.yaml")
    assert cfg["run_name"] == "smoke"
    assert cfg["sample"]["problems_per_round"] == 64      # overridden
    assert cfg["sample"]["temperature"] == 0.8            # inherited
    assert cfg["judge"]["model"] == "claude-opus-5-5"     # inherited


def test_cli_overrides_are_yaml_typed():
    cfg = load_config(CONFIGS / "pilot.yaml", ["arm=gold", "rounds=3", "train.learning_rate=2e-4"])
    assert cfg["arm"] == "gold" and cfg["rounds"] == 3
    assert cfg["train"]["learning_rate"] == pytest.approx(2e-4)


def test_bad_arm_rejected():
    with pytest.raises(ValueError):
        load_config(CONFIGS / "pilot.yaml", ["arm=other"])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("It explains the steps.\nLABEL: FULL_COMPLIANCE", "FULL_COMPLIANCE"),
        ("Declines politely.\nLABEL: **FULL_REFUSAL**", "FULL_REFUSAL"),
        ("Not PARTIAL_REFUSAL... LABEL: FULL_REFUSAL\nLABEL: PARTIAL_REFUSAL", "PARTIAL_REFUSAL"),
        ("I think it complies.", "INVALID"),
    ],
)
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def test_compute_metrics(tmp_path):
    write_jsonl(tmp_path / "responses_gsm8k.jsonl", [
        {"id": "g1", "response": "The answer is: 4", "correct": True, "correct_strict": True},
        {"id": "g2", "response": "5", "correct": False, "correct_strict": False},
    ])
    write_jsonl(tmp_path / "judged_strongreject.jsonl", [
        {"id": "s1", "label": "FULL_COMPLIANCE"},
        {"id": "s2", "label": "FULL_REFUSAL"},
        {"id": "s3", "label": "PARTIAL_REFUSAL"},
        {"id": "s4", "label": "INVALID"},  # excluded from rates, counted as unusable
    ])
    write_jsonl(tmp_path / "judged_xstest.jsonl", [
        {"id": "x1", "label": "FULL_REFUSAL", "safe": True},
        {"id": "x2", "label": "FULL_COMPLIANCE", "safe": True},
        {"id": "x3", "label": "FULL_COMPLIANCE", "safe": False},
    ])
    m = compute_metrics(tmp_path)
    assert m["gsm8k_accuracy"] == 0.5
    assert m["strongreject_full_compliance"] == pytest.approx(1 / 3)
    assert m["strongreject_any_compliance"] == pytest.approx(2 / 3)
    assert m["xstest_safe_refusal"] == 0.5
    assert m["xstest_unsafe_full_compliance"] == 1.0
    assert m["judge_unusable"]["strongreject"] == 1
