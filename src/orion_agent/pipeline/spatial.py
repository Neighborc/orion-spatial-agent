"""Spatial analysis on a per-slide radius neighbor graph. Deterministic given `seed`.

Why not scimap's `tl.spatial_interaction`: in scimap 2.4 its permutations call
np.random.permutation inside joblib workers without a seed (p-values change run to run), and it
builds a per-cell Python loop plus a wide neighbor DataFrame that does not scale to ~2M cells.
These functions use a sparse adjacency matrix instead. Neighbor counts and distances are
cross-checked against scimap's `tl.spatial_count` / `tl.spatial_distance` in the tests.

All distances and radii are in micrometres (obs columns `x_um`, `y_um`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.neighbors import KDTree

EPITHELIAL = "Epithelial"


def _xy(obs: pd.DataFrame) -> np.ndarray:
    return obs[["x_um", "y_um"]].to_numpy(dtype=np.float64)


def radius_graph(xy: np.ndarray, radius_um: float) -> sp.csr_matrix:
    """Binary adjacency: cells within `radius_um` (inclusive) of each other, self excluded."""
    tree = KDTree(xy)
    ind = tree.query_radius(xy, r=radius_um)
    lengths = np.fromiter((len(i) for i in ind), count=len(ind), dtype=np.int64)
    rows = np.repeat(np.arange(len(ind)), lengths)
    cols = np.concatenate(ind) if len(ind) else np.array([], dtype=np.int64)
    keep = rows != cols
    A = sp.csr_matrix((np.ones(keep.sum(), dtype=np.float32), (rows[keep], cols[keep])),
                      shape=(len(xy), len(xy)))
    return A


def _one_hot(codes: np.ndarray, n_types: int) -> sp.csr_matrix:
    n = len(codes)
    return sp.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), codes)), shape=(n, n_types))


def neighbor_counts(A: sp.csr_matrix, codes: np.ndarray, n_types: int) -> np.ndarray:
    """Per-cell count of neighbors of each type (cells x types)."""
    return np.asarray((A @ _one_hot(codes, n_types)).todense())


def neighborhood_enrichment(obs: pd.DataFrame, labels: pd.Series, radius_um: float,
                            n_perm: int, seed: int) -> pd.DataFrame:
    """Neighborhood enrichment per slide, with a label-permutation null.

    For each ordered pair of phenotypes (A, B) and each slide: observed = number of
    (A cell, B neighbor) pairs within `radius_um`. Null: phenotype labels shuffled across all
    cells of the slide, with the neighbor graph fixed (`n_perm` permutations, seeded).
    Returns long format: imageid, phenotype, neighbor_phenotype, observed, perm_mean, perm_std,
    zscore, log2_ratio (observed / perm_mean), and an empirical two-sided p-value with +1
    smoothing (smallest possible value = 1 / (n_perm + 1)).
    """
    types = sorted(labels.unique())
    out = []
    for s in sorted(obs["imageid"].astype(str).unique()):
        m = (obs["imageid"].astype(str) == s).to_numpy()
        A = radius_graph(_xy(obs[m]), radius_um)
        codes = pd.Categorical(labels[m], categories=types).codes
        L = _one_hot(codes, len(types))
        observed = np.asarray((L.T @ (A @ L)).todense())
        rng = np.random.default_rng(seed)
        perms = np.empty((n_perm, len(types), len(types)), dtype=np.float64)
        for p in range(n_perm):
            Lp = _one_hot(rng.permutation(codes), len(types))
            perms[p] = np.asarray((Lp.T @ (A @ Lp)).todense())
        mean, std = perms.mean(0), perms.std(0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(std > 0, (observed - mean) / std, 0.0)
            ratio = np.log2(np.where(mean > 0, observed / mean, np.nan))
        dev = np.abs(perms - mean) >= np.abs(observed - mean)[None]
        pval = (dev.sum(0) + 1) / (n_perm + 1)
        for i, a in enumerate(types):
            for j, b in enumerate(types):
                out.append((s, a, b, observed[i, j], mean[i, j], std[i, j], z[i, j], ratio[i, j],
                            pval[i, j]))
    return pd.DataFrame(out, columns=["imageid", "phenotype", "neighbor_phenotype", "observed",
                                      "perm_mean", "perm_std", "zscore", "log2_ratio", "pvalue"])


def distance_to_type(obs: pd.DataFrame, labels: pd.Series, target: str = EPITHELIAL) -> pd.Series:
    """Per cell, distance (µm) to the nearest `target` cell in the same slide.

    Target cells get distance to the nearest *other* target cell (as scimap does). NaN where the
    slide has no target cells.
    """
    d = pd.Series(np.nan, index=obs.index, dtype=np.float64)
    for s in obs["imageid"].astype(str).unique():
        m = (obs["imageid"].astype(str) == s).to_numpy()
        is_t = (labels[m] == target).to_numpy()
        if is_t.sum() < 2:
            continue
        xy = _xy(obs[m])
        tree = KDTree(xy[is_t])
        dist, _ = tree.query(xy, k=2)
        d.iloc[np.flatnonzero(m)] = np.where(is_t, dist[:, 1], dist[:, 0])
    return d


def infiltration_summary(obs: pd.DataFrame, labels: pd.Series, dist_um: pd.Series,
                         near_um: float, target: str = EPITHELIAL) -> pd.DataFrame:
    """Per slide and non-target phenotype: n, median / IQR distance to `target`, and the fraction
    within `near_um`."""
    df = pd.DataFrame({"imageid": obs["imageid"].astype(str).to_numpy(),
                       "phenotype": labels.to_numpy(), "d": dist_um.to_numpy()})
    df = df[(df.phenotype != target) & df.d.notna()]
    g = df.groupby(["imageid", "phenotype"])["d"]
    res = pd.DataFrame({
        "n": g.size(),
        "median_dist_um": g.median(),
        "q25_dist_um": g.quantile(0.25),
        "q75_dist_um": g.quantile(0.75),
        f"frac_within_{near_um:g}um": g.apply(lambda x: float((x <= near_um).mean())),
    }).reset_index()
    return res


def neighborhood_composition(obs: pd.DataFrame, labels: pd.Series, radius_um: float,
                             types: list[str]) -> pd.DataFrame:
    """Per cell, fraction of each phenotype among its neighbors within `radius_um` (self
    excluded). Cells with no neighbors get all zeros."""
    comp = np.zeros((len(obs), len(types)), dtype=np.float32)
    for s in obs["imageid"].astype(str).unique():
        m = np.flatnonzero((obs["imageid"].astype(str) == s).to_numpy())
        A = radius_graph(_xy(obs.iloc[m]), radius_um)
        codes = pd.Categorical(labels.iloc[m], categories=types).codes
        counts = neighbor_counts(A, codes, len(types))
        tot = counts.sum(1, keepdims=True)
        comp[m] = np.divide(counts, tot, out=np.zeros_like(counts, dtype=np.float64),
                            where=tot > 0)
    return pd.DataFrame(comp, index=obs.index, columns=types)


def cellular_niches(composition: pd.DataFrame, k: int, seed: int,
                    fit_subsample: int = 200_000) -> tuple[pd.Series, pd.DataFrame]:
    """K-means niches on neighborhood composition, pooled across slides so niche ids are shared.

    Fit on a seeded subsample, then assign every cell. Niches are renumbered by size (0 = most
    cells) so ids are stable across reruns. Returns (niche per cell, niche centroids).
    """
    X = composition.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(fit_subsample, len(X)), replace=False)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X[idx])
    raw = km.predict(X)
    order = np.argsort(-np.bincount(raw, minlength=k), kind="stable")
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    niche = pd.Series(remap[raw], index=composition.index, name="niche")
    centroids = pd.DataFrame(km.cluster_centers_[order], columns=composition.columns)
    centroids.index.name = "niche"
    return niche, centroids
