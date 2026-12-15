"""Load Orion-CRC single-cell tables into AnnData.

Tables are the per-slide `*-CRCnn.csv` files from s3://lin-2023-orion-crc/data/CRCnn/.
The first load converts a CSV to a float32 Parquet cache under `data/processed/` (gitignored),
which loads ~20x faster. Values are not changed by the cache.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

MARKERS = [
    "Hoechst", "AF1", "CD31", "CD45", "CD68", "Argo550", "CD4", "FOXP3", "CD8a", "CD45RO",
    "CD20", "PD-L1", "CD3e", "CD163", "E-cadherin", "PD-1", "Ki67", "Pan-CK", "SMA",
]
MORPHOLOGY = [
    "Area", "MajorAxisLength", "MinorAxisLength", "Eccentricity", "Solidity", "Extent",
    "Orientation",
]
COORDS = ["X_centroid", "Y_centroid"]


def find_table(slide: str, data_dir: Path) -> Path:
    """Path of the single-cell CSV for `slide` (e.g. 'CRC01')."""
    hits = sorted((Path(data_dir) / "orion" / slide).glob(f"*-{slide}.csv"))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"expected one table for {slide} under {data_dir}/orion/{slide}, found {len(hits)}. "
            f"Run scripts/download_tables.sh {slide}"
        )
    return hits[0]


def read_table(slide: str, data_dir: Path) -> pd.DataFrame:
    """Raw table for one slide, via the Parquet cache."""
    data_dir = Path(data_dir)
    cache = data_dir / "processed" / f"{slide}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(find_table(slide, data_dir), engine="pyarrow")
    missing = set(MARKERS + MORPHOLOGY + COORDS + ["CellID"]) - set(df.columns)
    if missing:
        raise ValueError(f"{slide}: table is missing columns {sorted(missing)}")
    float_cols = [c for c in df.columns if c != "CellID"]
    df[float_cols] = df[float_cols].astype(np.float32)
    df["CellID"] = df["CellID"].astype(np.int64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def to_anndata(df: pd.DataFrame, slide: str, pixel_size_um: float) -> ad.AnnData:
    """One slide's table as AnnData: X = raw marker means; obs = ids, coordinates, morphology.

    Coordinates stay in pixels in `X_centroid`/`Y_centroid` (scimap's defaults) and are also
    given in micrometres (`x_um`, `y_um`). obs_names are '<slide>_<CellID>', unique across slides.
    """
    obs = df[["CellID", *COORDS, *MORPHOLOGY]].copy()
    obs.insert(0, "imageid", pd.Categorical([slide] * len(df)))
    obs["x_um"] = obs["X_centroid"] * pixel_size_um
    obs["y_um"] = obs["Y_centroid"] * pixel_size_um
    obs.index = slide + "_" + df["CellID"].astype(str).values
    adata = ad.AnnData(
        X=df[MARKERS].to_numpy(dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(MARKERS, name="marker")),
    )
    adata.uns["pixel_size_um"] = pixel_size_um
    return adata


def load_slide(slide: str, data_dir: Path, pixel_size_um: float) -> ad.AnnData:
    return to_anndata(read_table(slide, data_dir), slide, pixel_size_um)


def subsample(adata: ad.AnnData, n: int, seed: int) -> ad.AnnData:
    """Uniform random subsample of `n` cells (all cells if n >= n_obs). Deterministic in `seed`."""
    if n >= adata.n_obs:
        return adata.copy()
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(adata.n_obs, size=n, replace=False))
    return adata[idx].copy()


def crop_roi(adata: ad.AnnData, x_um: tuple[float, float], y_um: tuple[float, float]) -> ad.AnnData:
    """Cells whose centroid falls in the half-open box [x0, x1) x [y0, y1), in micrometres."""
    o = adata.obs
    keep = (o.x_um >= x_um[0]) & (o.x_um < x_um[1]) & (o.y_um >= y_um[0]) & (o.y_um < y_um[1])
    return adata[keep.values].copy()
