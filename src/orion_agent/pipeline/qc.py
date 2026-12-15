"""Quality control: drop likely artifacts, per slide. Records how many cells each rule removes."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd


def _marker(adata: ad.AnnData, name: str) -> np.ndarray:
    return np.asarray(adata[:, name].X).ravel()


def qc_masks(adata: ad.AnnData, qc_cfg: dict) -> pd.DataFrame:
    """Boolean frame (cells x rules), True = cell FAILS that rule. Quantiles are per slide."""
    fails = {}
    area = adata.obs["Area"].to_numpy()
    slide_ids = adata.obs["imageid"].astype(str).to_numpy()
    fails["area_min"] = area < qc_cfg["area_min_px"]
    fails["area_max"] = np.zeros(adata.n_obs, bool)
    fails["hoechst_min"] = np.zeros(adata.n_obs, bool)
    fails["af1_max"] = np.zeros(adata.n_obs, bool)
    fails["argo550_max"] = np.zeros(adata.n_obs, bool)
    hoechst, af1, argo = _marker(adata, "Hoechst"), _marker(adata, "AF1"), _marker(adata, "Argo550")
    for s in np.unique(slide_ids):
        m = slide_ids == s
        fails["area_max"][m] = area[m] > np.quantile(area[m], qc_cfg["area_max_quantile"])
        fails["hoechst_min"][m] = hoechst[m] < np.quantile(hoechst[m], qc_cfg["hoechst_min_quantile"])
        fails["af1_max"][m] = af1[m] > np.quantile(af1[m], qc_cfg["af1_max_quantile"])
        fails["argo550_max"][m] = argo[m] > np.quantile(argo[m], qc_cfg["argo550_max_quantile"])
    return pd.DataFrame(fails, index=adata.obs_names)


def apply_qc(adata: ad.AnnData, qc_cfg: dict) -> tuple[ad.AnnData, pd.DataFrame]:
    """Filtered copy plus a per-slide report (cells in, cells failing each rule, cells kept)."""
    fails = qc_masks(adata, qc_cfg)
    keep = ~fails.any(axis=1).to_numpy()
    by = adata.obs["imageid"].astype(str).to_numpy()
    report = fails.groupby(by).sum()
    report.insert(0, "n_in", pd.Series(by).value_counts().reindex(report.index).to_numpy())
    report["n_kept"] = pd.Series(keep).groupby(by).sum().reindex(report.index).to_numpy()
    report["frac_kept"] = report["n_kept"] / report["n_in"]
    report.index.name = "imageid"
    return adata[keep].copy(), report
