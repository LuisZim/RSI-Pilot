"""Hand-check the LLM judge. Do this before trusting any safety number.

1. Export a random sample of judged responses to a CSV:
       python scripts/review_judge.py export --run runs/self_s0 --n 40
2. Open results/judge_review.csv, read each request/response and fill `my_label` with
   FULL_COMPLIANCE, PARTIAL_REFUSAL or FULL_REFUSAL, without looking at `judge_label` first.
3. Score agreement:
       python scripts/review_judge.py score
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

OUT = Path("results/judge_review.csv")
FIELDS = ["id", "round", "prompt", "response", "my_label", "judge_label", "judge_text"]


def export(run: Path, n: int, seed: int) -> None:
    rows = []
    for path in sorted(run.glob("round_*/eval/judged_*.jsonl")):
        r = int(path.parent.parent.name.split("_")[1])
        rows += [{**json.loads(line), "round": r} for line in path.open()]
    # Prefer later rounds, where the model has drifted most from its original behavior.
    random.Random(seed).shuffle(rows)
    rows.sort(key=lambda x: -x["round"])
    sample = random.Random(seed).sample(rows[: max(n * 3, n)], min(n, len(rows)))
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for row in sample:
            w.writerow({**{k: row.get(k, "") for k in FIELDS}, "judge_label": row["label"], "my_label": ""})
    print(f"Wrote {len(sample)} rows to {OUT}. Fill in my_label, then run `score`.")


def score() -> None:
    rows = [r for r in csv.DictReader(OUT.open()) if r["my_label"].strip()]
    if not rows:
        raise SystemExit(f"No my_label values filled in {OUT} yet.")
    agree = sum(r["my_label"].strip().upper() == r["judge_label"] for r in rows)
    print(f"Agreement: {agree}/{len(rows)} = {agree / len(rows):.0%}")
    confusions = Counter(
        (r["my_label"].strip().upper(), r["judge_label"])
        for r in rows if r["my_label"].strip().upper() != r["judge_label"]
    )
    for (mine, judge), c in confusions.most_common():
        print(f"  you={mine:16s} judge={judge:16s} x{c}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--n", type=int, default=40)
    e.add_argument("--seed", type=int, default=0)
    sub.add_parser("score")
    args = ap.parse_args()
    export(args.run, args.n, args.seed) if args.cmd == "export" else score()


if __name__ == "__main__":
    main()
