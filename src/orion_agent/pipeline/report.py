"""Figures for the reference pipeline. Static PNGs, kept small (< 300 KB) so they can be committed.

Colour roles follow one fixed scheme:
- categorical slots (fixed order, never cycled) for the 8 named phenotypes; grays for the
  'Other immune' / 'Unknown' remainder groups;
- spatial maps use small multiples (one phenotype highlighted per panel over gray context),
  because 8 hues are not separable in a scatter;
- diverging blue <-> red with a gray midpoint for enrichment z-scores.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# Named phenotypes take categorical slots in this fixed order (Treg is merged into CD4 T cells;
# see DESIGN.md). Remainder groups are gray.
NAMED = ["Epithelial", "CD8 T cell", "CD4 T cell", "B cell", "Macrophage", "Endothelial",
         "SMA+ stroma"]
PHENOTYPE_ORDER = [*NAMED, "Other immune", "Unknown"]
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLORS = dict(zip(NAMED, SLOTS)) | {"Other immune": "#b5b5b5", "Unknown": "#dcdcdc"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef",
                                                      "#f29a9a", "#b8282a"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 100,
})


def display_group(labels: pd.Series) -> pd.Series:
    """Fold parent-level remainders ('Immune', 'T cell') into 'Other immune' for display only."""
    return labels.replace({"Immune": "Other immune", "T cell": "Other immune"})


def fold_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Sum phenotype columns into display groups (e.g. 'Immune' + 'T cell' -> 'Other immune')."""
    groups = display_group(pd.Series(df.columns, index=df.columns))
    return df.T.groupby(groups.values, sort=False).sum().T


def _save(fig, path: Path, dpi: int = 110) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def composition_bars(comp: pd.DataFrame, path: Path) -> Path:
    """Stacked horizontal bar: phenotype fractions per slide."""
    c = comp.assign(group=display_group(comp["phenotype"]))
    wide = c.pivot_table(index="imageid", columns="group", values="fraction", aggfunc="sum")
    wide = wide.reindex(columns=[p for p in PHENOTYPE_ORDER if p in wide.columns]).fillna(0)
    n = comp.groupby("imageid")["n"].sum()
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(wide) + 1.6))
    left = np.zeros(len(wide))
    for col in wide.columns:
        v = wide[col].to_numpy()
        ax.barh(wide.index, v, left=left, color=COLORS[col], edgecolor="white", linewidth=1.5,
                height=0.62, label=col)
        for i, (x0, w) in enumerate(zip(left, v)):
            if w >= 0.06:
                ax.text(x0 + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7.5,
                        color=TEXT)
        left += v
    ax.set_yticks(range(len(wide)), [f"{s}\n(n = {n[s]:,})" for s in wide.index])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("Cell-type composition per slide (after QC)", loc="left")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.18), frameon=False, fontsize=8)
    return _save(fig, path)


RULE_SHORT = {"gmm_midpoint_top2": "midpoint", "gmm2_posterior": "posterior", "gmm2_fdr": "FDR"}


def gate_histograms(adata, gates: pd.DataFrame, slide: str, path: Path,
                    rules: dict[str, str] | None = None, alt_gates: pd.DataFrame | None = None,
                    alt_label: str = "alternative rule") -> Path:
    """log1p intensity histograms with the gate per marker, for one slide."""
    markers = list(gates.index)
    m = (adata.obs["imageid"].astype(str) == slide).to_numpy()
    ncol = 4
    nrow = int(np.ceil(len(markers) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 1.9 * nrow))
    for ax, mk in zip(axes.ravel(), markers):
        v = np.log1p(np.asarray(adata[m, mk].X).ravel())
        lo, hi = np.percentile(v, [0.05, 99.95])
        ax.hist(v, bins=120, range=(lo, hi), color="#84b9f3", edgecolor="none")
        g = gates.loc[mk, slide]
        ax.axvline(g, color="#1757ac", lw=1.5)
        if alt_gates is not None and not np.isclose(alt_gates.loc[mk, slide], g):
            ax.axvline(alt_gates.loc[mk, slide], color="#ec4647", lw=1.2, ls="--")
        ax.set_yscale("log")
        rule = f" [{RULE_SHORT.get(rules[mk], rules[mk])}]" if rules else ""
        ax.set_title(f"{mk}{rule}  {(v >= g).mean():.1%} +", fontsize=8.5, loc="left")
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(markers):]:
        ax.axis("off")
    note = "solid: gate used ([rule] in each title)"
    if alt_gates is not None:
        note += f";  dashed: {alt_label}, where different (comparison only)"
    fig.suptitle(f"{slide}: log1p marker intensity per cell, log-scaled counts\n{note}",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi=90)


def phenotype_maps(obs: pd.DataFrame, labels: pd.Series, slide: str, path: Path,
                   max_points: int = 120_000, seed: int = 0) -> Path:
    """Small multiples: each panel shows one phenotype over all cells in gray."""
    m = (obs["imageid"].astype(str) == slide).to_numpy()
    o, lab = obs[m], display_group(labels[m])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(o), size=min(max_points, len(o)), replace=False)
    x, y, lab = o["x_um"].to_numpy()[idx] / 1000, o["y_um"].to_numpy()[idx] / 1000, lab.to_numpy()[idx]
    panels = NAMED
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.2), sharex=True, sharey=True)
    for ax, p in zip(axes.ravel(), panels):
        ax.scatter(x, y, s=0.05, c="#dcdcdc", linewidths=0, rasterized=True)
        sel = lab == p
        ax.scatter(x[sel], y[sel], s=0.15, c=COLORS[p], linewidths=0, rasterized=True)
        ax.set_title(f"{p} ({sel.mean():.1%})", loc="left", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    axes[0, 0].invert_yaxis()  # image coordinates: y grows downward (shared across panels)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
        above = axes.ravel()[list(axes.ravel()).index(ax) - axes.shape[1]]
        above.xaxis.set_tick_params(labelbottom=True)
        above.set_xlabel("x (mm)")
    for ax in axes[-1]:
        ax.set_xlabel("x (mm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y (mm)")
    fig.suptitle(f"{slide}: cell positions by phenotype (random {len(idx):,} of {len(o):,} cells)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi=90)


def enrichment_heatmaps(enr: pd.DataFrame, path: Path, clip: float = 2.0) -> Path:
    """Neighborhood enrichment effect size per slide: log2(observed / permutation mean).

    With ~1.5M cells per slide nearly every z-score is extreme, so colour shows effect size;
    cells whose permutation p-value is not the minimum possible are hatched-out with a dot.
    """
    types = [p for p in NAMED if p in set(enr["phenotype"])]
    slides = sorted(enr["imageid"].unique())
    fig, axes = plt.subplots(1, len(slides), figsize=(4.1 * len(slides) + 0.8, 4.3))
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, slides):
        sub = enr[enr.imageid == s]
        r = sub.pivot(index="phenotype", columns="neighbor_phenotype",
                      values="log2_ratio").reindex(index=types, columns=types)
        p = sub.pivot(index="phenotype", columns="neighbor_phenotype",
                      values="pvalue").reindex(index=types, columns=types)
        im = ax.imshow(r.clip(-clip, clip), cmap=DIVERGING, vmin=-clip, vmax=clip)
        pmin = float(sub["pvalue"].min())
        for (i, j), pv in np.ndenumerate(p.to_numpy()):
            if pv > pmin * 1.0001:
                ax.text(j, i, "·", ha="center", va="center", fontsize=12, color=TEXT2)
        ax.set_xticks(range(len(types)), types, rotation=60, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(types)), types if ax is axes[0] else [], fontsize=7.5)
        ax.set_title(s, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label(f"log2(observed / expected), clipped at ±{clip:g}", fontsize=8)
    fig.suptitle("Neighborhood enrichment: column type next to row type, vs label permutation "
                 "(· = not significant at the permutation floor)", x=0.01, ha="left", fontsize=10)
    return _save(fig, path)


def distance_boxplots(obs: pd.DataFrame, labels: pd.Series, dist_um: pd.Series, path: Path,
                      near_um: float) -> Path:
    """Distance to nearest epithelial cell, per phenotype and slide (box: IQR, whiskers 5-95%)."""
    types = NAMED[1:]
    slides = sorted(obs["imageid"].astype(str).unique())
    lab = display_group(labels)
    fig, axes = plt.subplots(1, len(slides), figsize=(3.6 * len(slides), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, slides):
        m = (obs["imageid"].astype(str) == s).to_numpy()
        data = [dist_um[m & (lab == t).to_numpy()].dropna().to_numpy() for t in types]
        bp = ax.boxplot([np.clip(d, 0.5, None) for d in data], vert=False, whis=(5, 95),
                        showfliers=False, patch_artist=True, widths=0.6,
                        medianprops=dict(color=TEXT, lw=1.5))
        for patch, t in zip(bp["boxes"], types):
            patch.set(facecolor=COLORS[t], edgecolor="white")
        ax.axvline(near_um, color=TEXT2, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_yticks(range(1, len(types) + 1), types)
        ax.invert_yaxis()
        ax.set_title(s, loc="left")
        ax.set_xlabel("µm to nearest epithelial cell")
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.suptitle(f"Distance to epithelium by cell type (box = IQR, whiskers = 5th–95th pct; "
                 f"dotted = {near_um:g} µm)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path)


def niche_heatmap(centroids: pd.DataFrame, niche_frac: pd.DataFrame, path: Path) -> Path:
    """Niche centroids (mean neighborhood composition) plus each niche's share per slide."""
    cols = [c for c in PHENOTYPE_ORDER if c in centroids.columns] + \
           [c for c in centroids.columns if c not in PHENOTYPE_ORDER]
    C = centroids[cols]
    seq = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be",
                                                     "#0e3d7e"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.42 * len(C) + 2.2),
                                   gridspec_kw=dict(width_ratios=[len(cols), 3.2]))
    ax1.imshow(C.to_numpy(), cmap=seq, vmin=0, vmax=1, aspect="auto")
    for (i, j), v in np.ndenumerate(C.to_numpy()):
        if v >= 0.1:
            ax1.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                     color="white" if v > 0.55 else TEXT)
    ax1.set_xticks(range(len(cols)), cols, rotation=50, ha="right", fontsize=8)
    ax1.set_yticks(range(len(C)), [f"niche {i}" for i in C.index], fontsize=8)
    ax1.set_title("Mean neighborhood composition", loc="left")
    F = niche_frac.reindex(index=C.index).fillna(0)
    ax2.imshow(F.to_numpy(), cmap=seq, vmin=0, vmax=max(0.4, float(F.to_numpy().max())),
               aspect="auto")
    for (i, j), v in np.ndenumerate(F.to_numpy()):
        ax2.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                 color="white" if v > 0.55 * max(0.4, float(F.to_numpy().max())) else TEXT)
    ax2.set_xticks(range(F.shape[1]), F.columns, fontsize=8)
    ax2.set_yticks([])
    ax2.set_title("Share of cells", loc="left")
    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout()
    return _save(fig, path)
