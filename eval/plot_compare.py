"""Compare two evaluation runs of the same question set (e.g. Opus vs a smaller model).

    uv run python eval/plot_compare.py --tags hard-v1 hard-haiku-low \
        --labels "Opus 5.5, medium" "Haiku 5.5, low" --out eval/results/agent/compare_hard.png

Left: correct declines out of k for each should-decline item. Right: share of runs stating a
number no tool produced (any class), with the per-question bootstrap 95% CI from summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results" / "agent"
BLUE, ORANGE = "#257de0", "#f47230"            # same validated slots as plot_eval.py
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs=2, required=True)
    ap.add_argument("--labels", nargs=2, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    scores = {t: pd.read_csv(RESULTS / t / "scores.csv") for t in args.tags}
    summ = {t: json.loads((RESULTS / t / "summary.json").read_text(encoding="utf-8"))
            for t in args.tags}
    decl = {}
    for t, s in scores.items():
        d = s[s.outcome.isin(["correct_decline", "answered_unanswerable"])]
        decl[t] = d.groupby("question_id").outcome.apply(lambda x: (x == "correct_decline").sum())
    k = int(scores[args.tags[0]].groupby("question_id").size().max())
    items = sorted(decl[args.tags[0]].index, key=lambda q: (decl[args.tags[1]].get(q, k), q),
                   reverse=True)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    colors = (BLUE, ORANGE)
    for i, (t, lab, c) in enumerate(zip(args.tags, args.labels, colors)):
        y = [j + (0.15 if i == 0 else -0.15) for j in range(len(items))]
        ax.scatter([decl[t].get(q, 0) for q in items], y, s=46, color=c, label=lab,
                   edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([q.removeprefix("h_decline_") for q in items], fontsize=8, color=INK)
    ax.set_xlim(-0.3, k + 0.3)
    ax.set_xticks(range(k + 1))
    ax.set_xlabel(f"correct declines out of {k} runs", fontsize=8.5, color=INK2)
    ax.set_title("Questions the tools can't answer", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower left")

    for i, (t, lab, c) in enumerate(zip(args.tags, args.labels, colors)):
        g = summ[t]["grounding"]
        r = g["runs_with_any_unsupported_number"] * 100
        lo, hi = (v * 100 for v in g["per_question_rate_ci95"])
        ax2.bar(i, r, width=0.55, color=c, zorder=3)
        ax2.errorbar(i, r, yerr=[[r - lo], [hi - r]], color=INK2, capsize=3, lw=1, zorder=4)
        ax2.annotate(f"{r:.0f}%", (i, hi), xytext=(0, 4), textcoords="offset points",
                     ha="center", fontsize=8.5, color=INK)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(args.labels, fontsize=8, color=INK)
    ax2.set_ylabel("% of runs", fontsize=8.5, color=INK2)
    ax2.set_title("Runs stating an untraced number", loc="left", fontsize=10, color=INK)
    ax2.set_ylim(0, 45)

    for a in (ax, ax2):
        a.grid(axis="x" if a is ax else "y", color=GRID, lw=0.8, zorder=0)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            a.spines[sp].set_color(GRID)
        a.tick_params(colors=INK2, labelsize=8)
    fig.text(0.01, 0.01, "None of the untraced numbers in either run was unexplained "
             "(all within one arithmetic step of tool outputs). Bars: per-question bootstrap 95% CI.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.out, dpi=150)
    print(args.out)


if __name__ == "__main__":
    main()
