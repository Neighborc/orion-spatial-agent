"""Label-free checks of gate quality: lineage consistency.

Intensity histograms alone cannot validate a gate when a marker has no clear positive mode (e.g.
FOXP3 on Orion-CRC: a sharp background peak with a long tail). Lineage biology gives an
independent check that the gates never see: FOXP3+ and CD8a+ cells should be mostly CD3e+,
CD20+ B cells should be CD3e-, Pan-CK+ epithelium should be CD45-. For each check we report
P(B+ | A+) per slide, and whether it should be high or low.

Perfect values are not expected: signal spillover between touching cells and segmentation
errors produce some co-positivity under any gate.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd


def positivity(adata: ad.AnnData, gates: pd.DataFrame) -> pd.DataFrame:
    """Boolean frame (cells x gated markers): log1p(intensity) >= the slide's gate."""
    markers = list(gates.index)
    out = np.zeros((adata.n_obs, len(markers)), dtype=bool)
    slide_ids = adata.obs["imageid"].astype(str).to_numpy()
    X = np.asarray(adata[:, markers].X)
    for s in gates.columns:
        m = slide_ids == s
        out[m] = np.log1p(X[m]) >= gates[s].to_numpy()[None, :]
    return pd.DataFrame(out, index=adata.obs_names, columns=markers)


def lineage_consistency(pos: pd.DataFrame, imageid: pd.Series, checks: list[list[str]]
                        ) -> pd.DataFrame:
    """For each check [A, B, expect] with expect in {'high', 'low'}: P(B+ | A+) per slide.

    Returns long format: imageid, given, then, expect, n_given, p.
    """
    rows = []
    ids = imageid.astype(str).to_numpy()
    for s in sorted(set(ids)):
        p = pos[ids == s]
        for a, b, expect in checks:
            if expect not in ("high", "low"):
                raise ValueError(f"expect must be 'high' or 'low', got {expect!r}")
            given = p[a].to_numpy()
            n = int(given.sum())
            rows.append((s, a, b, expect, n, float(p[b].to_numpy()[given].mean()) if n else np.nan))
    return pd.DataFrame(rows, columns=["imageid", "given", "then", "expect", "n_given", "p"])


def consistency_score(lc: pd.DataFrame) -> pd.Series:
    """One number per slide: mean over checks of p (expect high) or 1 - p (expect low).
    1.0 = perfectly lineage-consistent. A summary for comparison, not a validated metric."""
    good = np.where(lc["expect"] == "high", lc["p"], 1 - lc["p"])
    return pd.Series(good, index=lc.index).groupby(lc["imageid"]).mean()


def gate_stability(adata: ad.AnnData, methods: dict[str, str], n_components: int,
                   fit_subsample: int, n_reps: int, seed: int, target_fdr: float = 0.05
                   ) -> pd.DataFrame:
    """Refit every gate on `n_reps` independent random subsamples (seeds seed+1 .. seed+n_reps).

    Returns per slide and marker: rule, gate mean / sd / min / max (log1p units), and the range
    of the resulting positive fraction over all cells of the slide.
    """
    from orion_agent.pipeline.phenotype import gate  # local import: avoid a cycle at import

    rows = []
    ids = adata.obs["imageid"].astype(str).to_numpy()
    for s in sorted(set(ids)):
        X = np.log1p(np.asarray(adata[ids == s, list(methods)].X, dtype=np.float64))
        n = len(X)
        for j, (m, rule) in enumerate(methods.items()):
            gs = []
            for r in range(1, n_reps + 1):
                rng = np.random.default_rng(seed + r)
                idx = rng.choice(n, size=min(fit_subsample, n), replace=False)
                gs.append(gate(X[idx, j], rule, n_components, seed + r, target_fdr))
            gs = np.asarray(gs)
            fp = np.array([(X[:, j] >= g).mean() for g in gs])
            rows.append((s, m, rule, gs.mean(), gs.std(ddof=1), gs.min(), gs.max(), fp.min(),
                         fp.max()))
    return pd.DataFrame(rows, columns=["imageid", "marker", "rule", "gate_mean", "gate_sd",
                                       "gate_min", "gate_max", "frac_pos_min", "frac_pos_max"])
