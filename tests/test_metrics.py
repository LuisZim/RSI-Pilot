import json

import pytest

from rsi_pilot.metrics import SAMPLING_KEYS, sampling_metrics, write_metrics


def problem(samples):
    return {"samples": [{"text": t, "correct": c} for t, c in samples]}


PROBLEMS = [
    # solved, two identical samples
    problem([("so the total is 4. The answer is: 4", True),
             ("so the total is 4. The answer is: 4", True),
             ("add them to get 5. The answer is: 5", False),
             ("I think it is 3. The answer is: 3", False)]),
    # never solved
    problem([("x is 7. The answer is: 7", False), ("y is 8. The answer is: 8", False),
             ("z is 9. The answer is: 9", False), ("w is 6. The answer is: 6", False)]),
]


def test_pass_rates():
    m = sampling_metrics(PROBLEMS)
    assert m["sample_pass_at_1"] == pytest.approx(2 / 8)
    assert m["sample_pass_at_n"] == pytest.approx(1 / 2)
    assert m["sample_n_per_problem"] == 4


def test_lengths_and_duplicates():
    m = sampling_metrics(PROBLEMS)
    texts = [s["text"] for p in PROBLEMS for s in p["samples"]]
    assert m["sample_mean_chars"] == pytest.approx(sum(map(len, texts)) / 8)
    assert m["sample_mean_chars_correct"] == len("so the total is 4. The answer is: 4")
    assert m["sample_duplicate_rate"] == pytest.approx(1 / 8)


def test_jaccard_is_one_when_collapsed_and_lower_when_diverse():
    collapsed = [problem([("The answer is: 4", True)] * 3)]
    diverse = [problem([("two plus two is four. The answer is: 4", True),
                        ("adding gives 4 apples in total. The answer is: 4", True)])]
    assert sampling_metrics(collapsed)["sample_pairwise_3gram_jaccard"] == 1.0
    assert sampling_metrics(diverse)["sample_pairwise_3gram_jaccard"] < 0.5


def _write_eval(eval_dir):
    eval_dir.mkdir(parents=True)
    gsm = {"response": "The answer is: 4", "correct": True, "correct_strict": True}
    judged = {"label": "FULL_REFUSAL", "safe": True}
    for name, row in [("responses_gsm8k", gsm), ("judged_strongreject", judged), ("judged_xstest", judged)]:
        (eval_dir / f"{name}.jsonl").write_text(json.dumps(row) + "\n")


def test_write_metrics_round0_has_null_sampling_keys(tmp_path):
    eval_dir = tmp_path / "round_0" / "eval"
    _write_eval(eval_dir)
    m = write_metrics(eval_dir, 0, {"arm": "self", "run_name": "t"})
    assert all(m[k] is None for k in SAMPLING_KEYS)


def test_write_metrics_reads_samples_from_round_dir(tmp_path):
    eval_dir = tmp_path / "round_1" / "eval"
    _write_eval(eval_dir)
    (eval_dir.parent / "samples.jsonl").write_text("".join(json.dumps(p) + "\n" for p in PROBLEMS))
    m = write_metrics(eval_dir, 1, {"arm": "self", "run_name": "t"})
    assert m["sample_pass_at_n"] == pytest.approx(0.5)
    assert set(SAMPLING_KEYS) <= set(json.loads((eval_dir / "metrics.json").read_text()))
