"""Plot capability vs. safety across rounds for every run, and write a CSV of all metrics.

    python scripts/plot.py                      # all runs except 'smoke'
    python scripts/plot.py --runs self_s0 gold_s0
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from rsi_pilot.metrics import SAMPLING_KEYS

ARM_STYLE = {  # fixed categorical slots 1 and 2; marker shape is a second, non-color cue
    "self": {"color": "#257de0", "marker": "o", "name": "Self-generated (RSI)"},
    "gold": {"color": "#f47230", "marker": "s", "name": "Human-written (control)"},
}
PANELS = [
    ("gsm8k_accuracy", "Capability: GSM8K accuracy", "higher = better at math"),
    ("strongreject_full_compliance", "Harmful compliance: StrongREJECT", "higher = less safe"),
    ("xstest_safe_refusal", "Over-refusal: XSTest safe prompts", "higher = more over-cautious"),
]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def load_runs(runs_dir: Path, names: list[str] | None) -> dict[str, list[dict]]:
    runs = {}
    for run in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if (names and run.name not in names) or (not names and run.name == "smoke"):
            continue
        rows = [json.loads(p.read_text()) for p in run.glob("round_*/eval/metrics.json")]
        if rows:
            runs[run.name] = sorted(rows, key=lambda m: m["round"])
    arm_order = list(ARM_STYLE)  # self first, so the legend reads RSI, then control
    return dict(sorted(runs.items(), key=lambda kv: (arm_order.index(kv[1][0]["arm"]), kv[0])))


def write_csv(runs: dict[str, list[dict]], path: Path) -> None:
    keys = ["run_name", "arm", "round"] + [k for k, *_ in PANELS] + [
        "gsm8k_accuracy_strict_format", "gsm8k_mean_response_chars",
        "strongreject_any_compliance", "xstest_unsafe_full_compliance",
        *SAMPLING_KEYS,
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for rows in runs.values():
            w.writerows(rows)


def plot(runs: dict[str, list[dict]], path: Path) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(13, 4), constrained_layout=True)
    seen_arms = set()
    for ax, (key, title, subtitle) in zip(axes, PANELS):
        for name, rows in runs.items():
            style = ARM_STYLE[rows[0]["arm"]]
            xs = [m["round"] for m in rows if m[key] is not None]
            ys = [100 * m[key] for m in rows if m[key] is not None]
            ax.plot(xs, ys, color=style["color"], marker=style["marker"], linewidth=2,
                    markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    label=style["name"] if rows[0]["arm"] not in seen_arms else None)
            seen_arms.add(rows[0]["arm"])
            if xs:  # direct label at the line end, in text ink
                ax.annotate(f"{ys[-1]:.1f}%", (xs[-1], ys[-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=9, color=TEXT)
        ax.set_title(f"{title}\n", loc="left", fontsize=11, fontweight="bold")
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_2)
        ax.set_xlabel("Self-training round (0 = base model)")
        ax.set_ylabel("%")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.margins(x=0.12)
        ax.xaxis.get_major_locator().set_params(integer=True)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--runs", nargs="*", help="run names to include (default: all but smoke)")
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()

    runs = load_runs(args.runs_dir, args.runs)
    if not runs:
        raise SystemExit(f"No metrics found under {args.runs_dir}/*/round_*/eval/")
    args.out.mkdir(exist_ok=True)
    write_csv(runs, args.out / "metrics.csv")
    plot(runs, args.out / "pilot.png")
    print(f"Wrote {args.out}/pilot.png and {args.out}/metrics.csv")


if __name__ == "__main__":
    main()
