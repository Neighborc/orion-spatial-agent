"""Phenotyping by hierarchical gating, using scimap.

1. `compute_gates`: per slide and marker, fit a Gaussian mixture to log1p(intensity) and place a
   gate, returned as a table so every gate is recorded. Three rules (config `gating.method`, with
   per-marker `method_overrides`):
   - `gmm_midpoint_top2`: scimap's automatic-gating rule, the midpoint of the two highest of n
     component means. Splits large positive populations (gate lands inside the positive mode).
   - `gmm2_posterior`: two components, gate where P(high | x) = 0.5.
   - `gmm2_fdr`: two components, lowest gate whose expected false-discovery rate among called
     positives is <= a target (adapted from Lin et al. 2023, CycIF_findcutoff.m / falserate.m,
     github.com/labsyspharm/orion-crc, MIT).
   On Orion-CRC the 2-component rules over-call dim, rare markers (their "high" component is
   the background's tail), so the default is per marker; see `gating_qc.py` and DESIGN.md.
   (We don't use scimap's own `method='by_image'` GMM path: in scimap 2.4 it maps fitted gates
   back by marker name only, so one slide's gates can overwrite another's.)
2. `rescale`: scimap `pp.rescale` with those explicit gates. Per slide and marker, log1p values
   below the gate are min-max scaled to [0, 0.5) and values above to [0.5, 1].
3. `phenotype`: scimap `tl.phenotype_cells` with the workflow in configs/phenotype_workflow.csv.
   At each level, a cell takes the sibling phenotype with the highest score if any score is
   >= 0.5; otherwise it keeps its parent's label (or 'Unknown' at the top level).
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from orion_agent._compat import import_scimap

GATE_METHODS = ("gmm_midpoint_top2", "gmm2_posterior", "gmm2_fdr")


def _clipped(values: np.ndarray) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [0.01, 99.99])
    return np.clip(v, lo, hi).reshape(-1, 1)


def gmm_gate(values: np.ndarray, n_components: int, seed: int) -> float:
    """scimap's rule: midpoint of the two highest GMM component means.

    Fails when the positive population is large: the extra components then split the positive
    mode, and the gate lands inside it (see tests/test_phenotype.py). Kept for comparison.
    """
    v = _clipped(values)
    gmm = GaussianMixture(n_components=max(2, n_components), random_state=seed).fit(v)
    means = np.sort(gmm.means_.ravel())
    return float((means[-2] + means[-1]) / 2)


def gmm2_posterior_gate(values: np.ndarray, seed: int) -> float:
    """Two-component GMM; gate where P(high component | x) crosses 0.5, between the two means.

    Falls back to the midpoint of the means if the posterior does not cross in that interval.
    """
    v = _clipped(values)
    gmm = GaussianMixture(n_components=2, random_state=seed).fit(v)
    lo_c, hi_c = np.argsort(gmm.means_.ravel())
    m_lo, m_hi = gmm.means_.ravel()[[lo_c, hi_c]]
    grid = np.linspace(m_lo, m_hi, 2001).reshape(-1, 1)
    p_hi = gmm.predict_proba(grid)[:, hi_c]
    cross = np.flatnonzero(p_hi >= 0.5)
    if len(cross) == 0 or cross[0] == 0:
        return float((m_lo + m_hi) / 2)
    return float(grid[cross[0], 0])


def gmm2_fdr_gate(values: np.ndarray, seed: int, target_fdr: float = 0.05) -> float:
    """Two-component GMM; lowest x (from the background mean up) whose expected FDR among cells
    called positive is <= `target_fdr`:

        FDR(x) = a(1 - Phi_bg(x)) / (a(1 - Phi_bg(x)) + b(1 - Phi_hi(x)))

    with a, b the component weights. Adapted from Lin et al. 2023 (CycIF_findcutoff.m, which
    minimises (FDR - target)^2 over a percentile range; for a decreasing FDR this is the same
    point). Falls back to the 99.9th percentile if the target is never reached.
    """
    v = _clipped(values)
    gmm = GaussianMixture(n_components=2, random_state=seed).fit(v)
    o = np.argsort(gmm.means_.ravel())
    mu = gmm.means_.ravel()[o]
    sd = np.sqrt(gmm.covariances_.ravel()[o])
    w = gmm.weights_[o]
    x = np.linspace(mu[0], np.percentile(v, 99.9), 4001)
    a, b = w[0] * norm.sf(x, mu[0], sd[0]), w[1] * norm.sf(x, mu[1], sd[1])
    ok = np.flatnonzero(a / (a + b) <= target_fdr)
    return float(x[ok[0]] if len(ok) else x[-1])


def gate(values: np.ndarray, method: str, n_components: int, seed: int,
         target_fdr: float = 0.05) -> float:
    if method == "gmm2_posterior":
        return gmm2_posterior_gate(values, seed)
    if method == "gmm_midpoint_top2":
        return gmm_gate(values, n_components, seed)
    if method == "gmm2_fdr":
        return gmm2_fdr_gate(values, seed, target_fdr)
    raise ValueError(f"unknown gating method {method!r}; expected one of {GATE_METHODS}")


def marker_methods(gating_cfg: dict) -> dict[str, str]:
    """Gating rule per marker: the default `method`, then `method_overrides`."""
    over = gating_cfg.get("method_overrides") or {}
    unknown = set(over) - set(gating_cfg["markers"])
    if unknown:
        raise ValueError(f"method_overrides for markers not gated: {sorted(unknown)}")
    return {m: over.get(m, gating_cfg["method"]) for m in gating_cfg["markers"]}


def compute_gates(adata: ad.AnnData, markers: list[str], n_components: int,
                  fit_subsample: int, seed: int, method: str | dict[str, str] = "gmm2_posterior",
                  target_fdr: float = 0.05) -> pd.DataFrame:
    """Gates in log1p space: index = marker, one column per slide (scimap's gate-table layout).

    `method` is one rule for all markers, or a {marker: rule} mapping.
    """
    methods = method if isinstance(method, dict) else dict.fromkeys(markers, method)
    gates = {}
    for s in adata.obs["imageid"].astype(str).unique():
        sub = adata[adata.obs["imageid"].astype(str).to_numpy() == s]
        rng = np.random.default_rng(seed)
        idx = np.arange(sub.n_obs)
        if sub.n_obs > fit_subsample:
            idx = np.sort(rng.choice(sub.n_obs, size=fit_subsample, replace=False))
        X = np.log1p(np.asarray(sub[:, markers].X)[idx])
        gates[s] = {m: gate(X[:, j], methods[m], n_components, seed, target_fdr)
                    for j, m in enumerate(markers)}
    out = pd.DataFrame(gates)
    out.index.name = "markers"
    return out


def rescale(adata: ad.AnnData, gates: pd.DataFrame) -> ad.AnnData:
    """AnnData restricted to the gated markers, with X rescaled by scimap (0.5 = gate)."""
    sm = import_scimap()
    markers = list(gates.index)
    sub = ad.AnnData(
        X=np.asarray(adata[:, markers].X, dtype=np.float64),
        obs=adata.obs[["imageid"]].copy(),
        var=pd.DataFrame(index=pd.Index(markers)),
    )
    return sm.pp.rescale(sub, gate=gates.copy(), log=True, imageid="imageid", verbose=False)


def phenotype(scaled: ad.AnnData, workflow: pd.DataFrame, label: str = "phenotype") -> pd.Series:
    """Phenotype label per cell, from scimap's hierarchical gating."""
    sm = import_scimap()
    out = sm.tl.phenotype_cells(scaled.copy(), phenotype=workflow, gate=0.5, label=label,
                                imageid="imageid", verbose=False)
    return out.obs[label].astype(str)


def run_phenotyping(adata: ad.AnnData, gating_cfg: dict, workflow: pd.DataFrame, seed: int,
                    keep_scaled: bool = True) -> tuple[pd.Series, pd.DataFrame, ad.AnnData | None]:
    """Returns (labels, gates, scaled AnnData or None).

    Runs one slide at a time: gates, rescaling and phenotype calls are all per slide, so the
    result is identical to a pooled run, at a fraction of the peak memory (scimap works on
    float64 pandas frames).
    """
    gates = compute_gates(adata, gating_cfg["markers"], gating_cfg["gmm_components"],
                          gating_cfg["fit_subsample"], seed, method=marker_methods(gating_cfg),
                          target_fdr=gating_cfg.get("target_fdr", 0.05))
    slide_ids = adata.obs["imageid"].astype(str).to_numpy()
    labels, scaled_parts = [], []
    for s in gates.columns:
        scaled = rescale(adata[slide_ids == s], gates[[s]])
        labels.append(phenotype(scaled, workflow))
        if keep_scaled:
            scaled_parts.append(scaled)
        del scaled
    labels = pd.concat(labels).reindex(adata.obs_names)
    scaled = ad.concat(scaled_parts)[adata.obs_names] if keep_scaled else None
    return labels, gates, scaled


def composition(labels: pd.Series, imageid: pd.Series) -> pd.DataFrame:
    """Cell counts and fractions per slide and phenotype (long format)."""
    df = pd.DataFrame({"imageid": imageid.astype(str).to_numpy(), "phenotype": labels.to_numpy()})
    counts = df.groupby(["imageid", "phenotype"]).size().rename("n").reset_index()
    counts["fraction"] = counts["n"] / counts.groupby("imageid")["n"].transform("sum")
    return counts
