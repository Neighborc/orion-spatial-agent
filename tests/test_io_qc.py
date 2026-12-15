import numpy as np
import pandas as pd
import pytest

from orion_agent.pipeline import io, qc
from tests.conftest import PIXEL_UM, make_table


def test_to_anndata_layout():
    df, _ = make_table(100, seed=0)
    a = io.to_anndata(df, "CRC99", PIXEL_UM)
    assert list(a.var_names) == io.MARKERS
    assert a.obs_names[0] == "CRC99_1" and a.obs_names.is_unique
    np.testing.assert_allclose(a.obs.x_um, df.X_centroid * PIXEL_UM, rtol=1e-6)
    np.testing.assert_allclose(a[:, "CD45"].X.ravel(), df["CD45"])


def test_read_table_cache_roundtrip(tmp_path):
    df, _ = make_table(50, seed=1)
    d = tmp_path / "orion" / "CRC77"
    d.mkdir(parents=True)
    df.to_csv(d / "P00-CRC77.csv", index=False)
    first = io.read_table("CRC77", tmp_path)
    assert (tmp_path / "processed" / "CRC77.parquet").exists()
    second = io.read_table("CRC77", tmp_path)
    pd.testing.assert_frame_equal(first, second)
    np.testing.assert_allclose(first["Pan-CK"], df["Pan-CK"], rtol=1e-6)


def test_find_table_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_tables"):
        io.find_table("CRC01", tmp_path)


def test_subsample_and_crop():
    df, _ = make_table(400, seed=2)
    a = io.to_anndata(df, "S", PIXEL_UM)
    s1, s2 = io.subsample(a, 100, seed=3), io.subsample(a, 100, seed=3)
    assert s1.n_obs == 100 and list(s1.obs_names) == list(s2.obs_names)
    assert io.subsample(a, 10_000, seed=3).n_obs == a.n_obs
    x0, x1 = float(a.obs.x_um.min()), float(a.obs.x_um.median())
    c = io.crop_roi(a, (x0, x1), (-1e9, 1e9))
    assert (c.obs.x_um >= x0).all() and (c.obs.x_um < x1).all()
    assert c.n_obs == int(((a.obs.x_um >= x0) & (a.obs.x_um < x1)).sum())


def test_qc_rules_flag_the_right_cells():
    df, _ = make_table(1000, seed=4)
    df.loc[0, "Area"] = 10             # too small
    df.loc[1, "Hoechst"] = 1           # dim nucleus
    df.loc[2, "AF1"] = 1e6             # autofluorescent
    df.loc[3, "Argo550"] = 1e6         # bright debris
    df.loc[4, "Area"] = 1e5            # too large
    a = io.to_anndata(df, "S", PIXEL_UM)
    cfg = dict(area_min_px=50, area_max_quantile=0.999, hoechst_min_quantile=0.001,
               af1_max_quantile=0.999, argo550_max_quantile=0.999)
    fails = qc.qc_masks(a, cfg)
    assert fails.iloc[0]["area_min"] and fails.iloc[1]["hoechst_min"]
    assert fails.iloc[2]["af1_max"] and fails.iloc[3]["argo550_max"] and fails.iloc[4]["area_max"]
    kept, report = qc.apply_qc(a, cfg)
    assert not set(a.obs_names[:5]) & set(kept.obs_names)
    assert report.loc["S", "n_in"] == 1000 and report.loc["S", "n_kept"] == kept.n_obs


def test_qc_quantiles_are_per_slide(two_slides):
    adata, _ = two_slides
    a = adata.copy()
    s2 = (a.obs.imageid == "S2").to_numpy()
    a.X[s2, list(a.var_names).index("AF1")] *= 10   # S2 uniformly brighter: same fraction dropped
    _, report = qc.apply_qc(a, dict(area_min_px=0, area_max_quantile=1.0, hoechst_min_quantile=0,
                                    af1_max_quantile=0.99, argo550_max_quantile=1.0))
    assert abs(report.loc["S1", "af1_max"] - report.loc["S2", "af1_max"]) <= 2
