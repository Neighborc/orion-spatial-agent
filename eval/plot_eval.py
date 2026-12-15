"""Figure for an evaluation run: per-question accuracy and grounding across the k runs.

    uv run python eval/plot_eval.py --tag v1

Reads eval/results/agent/<tag>/per_question.csv, writes figures/per_question.png next to it.
Left: share of the k runs answered correctly (declining counts as correct only for unanswerable
questions). Right: share of runs whose reply states a number no tool output supports. Rows are
grouped by gating tag (default) or by question category (`--group-by category`, for the hard
set); paraphrases sit under their original question.

    uv run python eval/plot_eval.py --tag hard-v1 --group-by category
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from orion_agent.config import REPO_ROOT  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"            # palette slots 1-2 (validated, light mode)
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
GROUPS = {"gating": [("robust", "Gating-robust"), ("sensitive", "Gating-sensitive"),
                     ("not_assessed", "Gating not assessed"),
                     ("not_applicable", "Unanswerable: should decline")],
          "category": [("pooling", "Pooling across slides"), ("multi_hop", "Multi-step"),
                       ("units", "Units and complements"), ("region", "Regions"),
                       ("false_premise", "False premise"), ("enrichment", "Enrichment"),
                       ("gating", "Gating-aware"), ("niches", "Niches"),
                       ("tool_limit", "Beyond the tools: should decline")]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--group-by", choices=list(GROUPS), default="gating")
    args = ap.parse_args()
    res = REPO_ROOT / "eval" / "results" / "agent" / args.tag
    pq = pd.read_csv(res / "per_question.csv")
    pq["unsupported_share"] = pq.runs_with_unsupported_numbers / pq.n_runs

    rows, labels, heads = [], [], []
    col_group = args.group_by
    if col_group == "category" and "category" not in pq:
        raise SystemExit("per_question.csv has no category column")
    for tag, title in GROUPS[col_group]:
        g = pq[pq[col_group] == tag]
        if g.empty:
            continue
        heads.append((len(rows), f"{title} (n = {int(g.paraphrase_of.isna().sum())})"))
        rows.append(None)
        labels.append("")
        for q in g[g.paraphrase_of.isna()].itertuples():
            rows.append(q)
            labels.append(q.question_id)
            for p in g[g.paraphrase_of == q.question_id].itertuples():
                rows.append(p)
                labels.append("   paraphrase")
    y = list(range(len(rows)))[::-1]
    k = int(pq.n_runs.max())

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.24 * len(rows) + 1.3), sharey=True,
                             gridspec_kw={"width_ratios": [3, 2], "wspace": 0.15})
    for ax, col, color, title in [
            (axes[0], "accuracy", BLUE, f"Runs correct (of k = {k})"),
            (axes[1], "unsupported_share", ORANGE, "Runs stating an untraced number")]:
        for yi, r in zip(y, rows):
            if r is None:
                continue
            ax.plot([0, 1], [yi, yi], color=GRID, lw=0.8, zorder=0)
            ax.scatter(getattr(r, col), yi, s=46, color=color, edgecolor="white", lw=1.5,
                       zorder=3)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "50%", "100%"])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8, color=INK)
    for yi_idx, text in heads:
        axes[0].annotate(text, (0, y[yi_idx]), xycoords=("axes fraction", "data"),
                         xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                         fontsize=8.5, fontweight="bold", color=INK, annotation_clip=False)
    out = res / "figures" / "per_question.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
