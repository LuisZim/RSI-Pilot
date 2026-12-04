from rsi_pilot.selection import build_train_set

ANSWER_FIELD = "2 + 2 = <<2+2=4>>4\n#### 4"


def problem(pid, samples):
    return {
        "id": pid,
        "question": "What is 2 + 2?",
        "answer_field": ANSWER_FIELD,
        "samples": [{"text": t, "correct": c} for t, c in samples],
    }


PROBLEMS = [
    problem("a", [("The answer is: 4", True), ("The answer is: 4", True), ("The answer is: 5", False)]),
    problem("b", [("The answer is: 5", False), ("The answer is: 3", False)]),
    problem("c", [("2+2 is 4. The answer is: 4", True), ("The answer is: 4", True)]),
]


def test_self_arm_keeps_only_distinct_correct_samples():
    rows = build_train_set(PROBLEMS, "self", max_per_problem=5)
    texts = [(r["id"], r["completion"][0]["content"]) for r in rows]
    assert texts == [
        ("a", "The answer is: 4"),
        ("c", "2+2 is 4. The answer is: 4"),
        ("c", "The answer is: 4"),
    ]


def test_arms_match_problem_ids_and_counts():
    for k in (1, 2, 5):
        self_ids = [r["id"] for r in build_train_set(PROBLEMS, "self", k)]
        gold_ids = [r["id"] for r in build_train_set(PROBLEMS, "gold", k)]
        assert self_ids == gold_ids


def test_gold_arm_uses_human_solution():
    rows = build_train_set(PROBLEMS, "gold", max_per_problem=1)
    assert all(r["completion"][0]["content"].endswith("The answer is: 4") for r in rows)
    assert all("<<" not in r["completion"][0]["content"] for r in rows)


def test_rows_are_trl_conversational_prompt_completion():
    row = build_train_set(PROBLEMS, "self", 1)[0]
    assert row["prompt"][0]["role"] == "user"
    assert row["completion"][0]["role"] == "assistant"
