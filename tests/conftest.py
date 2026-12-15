"""Synthetic Orion-like data with known cell types, positions and intensities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from orion_agent.pipeline.io import COORDS, MARKERS, MORPHOLOGY, to_anndata

PIXEL_UM = 0.325
BACKGROUND, POSITIVE = 200.0, 2500.0

# Ground-truth type -> markers that are positive.
TYPE_MARKERS = {
    "Epithelial": ["Pan-CK", "E-cadherin"],
    "CD8 T cell": ["CD45", "CD3e", "CD8a"],
    "CD4 T cell": ["CD45", "CD3e", "CD4"],
    "Treg": ["CD45", "CD3e", "CD4", "FOXP3"],
    "B cell": ["CD45", "CD20"],
    "Macrophage": ["CD45", "CD68", "CD163"],
    "Endothelial": ["CD31"],
    "SMA+ stroma": ["SMA"],
}


def make_table(n: int, seed: int, segregated: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """A slide-like table with `n` cells on a jittered grid (~10 µm spacing).

    segregated=True: left third epithelial, the rest a mix of the other types (so epithelial
    cells cluster together). Returns (table, true type per cell).
    """
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n)))
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    spacing_px = 10 / PIXEL_UM
    x = (gx.ravel()[:n] + rng.uniform(-0.2, 0.2, n)) * spacing_px + 100
    y = (gy.ravel()[:n] + rng.uniform(-0.2, 0.2, n)) * spacing_px + 100
    others = [t for t in TYPE_MARKERS if t != "Epithelial"]
    if segregated:
        epi = gx.ravel()[:n] < side / 3
        types = np.where(epi, "Epithelial", rng.choice(others, n))
    else:
        types = rng.choice(list(TYPE_MARKERS), n)
    df = pd.DataFrame({"CellID": np.arange(1, n + 1)})
    for m in MARKERS:
        df[m] = BACKGROUND * rng.lognormal(0, 0.15, n)
    df["Hoechst"] = 5000 * rng.lognormal(0, 0.3, n)
    for t, ms in TYPE_MARKERS.items():
        sel = types == t
        for m in ms:
            df.loc[sel, m] = POSITIVE * rng.lognormal(0, 0.3, sel.sum())
    df["X_centroid"], df["Y_centroid"] = x, y
    for c in MORPHOLOGY:
        df[c] = 1.0
    df["Area"] = rng.normal(400, 60, n).clip(80, None)
    df = df[["CellID", *MARKERS, *COORDS, *MORPHOLOGY]]
    df[[c for c in df.columns if c != "CellID"]] = df.drop(columns="CellID").astype(np.float32)
    return df, types


@pytest.fixture(scope="session")
def two_slides():
    """AnnData with two synthetic slides plus the true labels (aligned to obs_names)."""
    import anndata as ad

    parts, truth = [], []
    for i, s in enumerate(["S1", "S2"]):
        df, types = make_table(4000, seed=10 + i)
        a = to_anndata(df, s, PIXEL_UM)
        parts.append(a)
        truth.append(pd.Series(types, index=a.obs_names))
    adata = ad.concat(parts, merge="same", uns_merge="same")
    return adata, pd.concat(truth)
