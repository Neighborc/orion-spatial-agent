import anndata as ad
import numpy as np
import pandas as pd
import pytest

from orion_agent._compat import import_scimap
from orion_agent.pipeline import spatial as spx


def _obs(xy_um, imageid="S"):
    xy = np.asarray(xy_um, dtype=float)
    return pd.DataFrame({"imageid": imageid, "x_um": xy[:, 0], "y_um": xy[:, 1]},
                        index=[f"c{i}" for i in range(len(xy))])


def test_radius_graph_known_layout():
    A = spx.radius_graph(np.array([[0, 0], [3, 0], [10, 0], [0, 4]], float), radius_um=5)
    assert A.diagonal().sum() == 0
    expected = {(0, 1), (1, 0), (0, 3), (3, 0), (1, 3), (3, 1)}   # dist(1,3) = 5 -> inclusive
    assert set(zip(*A.nonzero())) == expected


def test_distance_to_type_known_values():
    obs = _obs([[0, 0], [10, 0], [30, 0], [0, 7]])
    labels = pd.Series(["Epithelial", "T", "T", "Epithelial"], index=obs.index)
    d = spx.distance_to_type(obs, labels)
    np.testing.assert_allclose(d.to_numpy(), [7, 10, 30, 7])


def test_distance_nan_without_target():
    obs = _obs([[0, 0], [1, 1]])
    d = spx.distance_to_type(obs, pd.Series(["T", "B"], index=obs.index))
    assert d.isna().all()


@pytest.fixture(scope="module")
def segregated():
    """Two blocks: type A on the left, type B on the right, plus a mixed slide."""
    rng = np.random.default_rng(0)
    g = np.array([(i, j) for i in range(40) for j in range(40)], float) * 10
    obs = _obs(g + rng.uniform(-1, 1, g.shape), imageid="seg")
    lab = pd.Series(np.where(g[:, 0] < 200, "A", "B"), index=obs.index)
    obs2 = _obs(g, imageid="mix")
    obs2.index = [f"m{i}" for i in range(len(g))]
    lab2 = pd.Series(rng.choice(["A", "B"], len(g)), index=obs2.index)
    return pd.concat([obs, obs2]), pd.concat([lab, lab2])


def test_enrichment_direction_and_determinism(segregated):
    obs, lab = segregated
    r1 = spx.neighborhood_enrichment(obs, lab, radius_um=15, n_perm=50, seed=1)
    r2 = spx.neighborhood_enrichment(obs, lab, radius_um=15, n_perm=50, seed=1)
    pd.testing.assert_frame_equal(r1, r2)
    seg = r1[r1.imageid == "seg"].set_index(["phenotype", "neighbor_phenotype"])
    assert seg.loc[("A", "A"), "zscore"] > 10 and seg.loc[("A", "B"), "zscore"] < -10
    assert seg.loc[("A", "B"), "pvalue"] == pytest.approx(1 / 51)
    mix = r1[r1.imageid == "mix"]
    assert mix.zscore.abs().max() < 4


def test_composition_and_niches(segregated):
    obs, lab = segregated
    comp = spx.neighborhood_composition(obs, lab, radius_um=15, types=["A", "B"])
    np.testing.assert_allclose(comp.sum(1), 1.0, atol=1e-6)
    n1, _ = spx.cellular_niches(comp, k=2, seed=0)
    n2, _ = spx.cellular_niches(comp, k=2, seed=0)
    pd.testing.assert_series_equal(n1, n2)
    seg = obs.imageid == "seg"
    # deep inside each block the niche matches the block
    inner_a = seg & (obs.x_um < 150)
    inner_b = seg & (obs.x_um > 250)
    assert n1[inner_a].nunique() == 1 and n1[inner_b].nunique() == 1
    assert n1[inner_a].iloc[0] != n1[inner_b].iloc[0]
    assert np.bincount(n1)[0] >= np.bincount(n1)[1]   # niche 0 is the largest


def test_infiltration_summary():
    obs = _obs([[0, 0], [5, 0], [50, 0], [0, 1], [100, 100]])
    lab = pd.Series(["Epithelial", "T", "T", "Epithelial", "B"], index=obs.index)
    d = spx.distance_to_type(obs, lab)
    s = spx.infiltration_summary(obs, lab, d, near_um=20).set_index("phenotype")
    assert s.loc["T", "n"] == 2 and s.loc["T", "frac_within_20um"] == 0.5
    assert s.loc["T", "median_dist_um"] == pytest.approx((5 + 50) / 2)


# --- cross-checks against scimap (independent implementation of the same quantities) ---

def _scimap_adata(obs, labels, pixel_um=0.325):
    o = obs.copy()
    o["X_centroid"], o["Y_centroid"] = o.x_um / pixel_um, o.y_um / pixel_um
    o["phenotype"] = labels.values
    return ad.AnnData(X=np.zeros((len(o), 1), np.float32), obs=o)


def test_matches_scimap_spatial_count(segregated):
    sm = import_scimap()
    obs, lab = segregated
    a = sm.tl.spatial_count(_scimap_adata(obs, lab), radius=15 / 0.325, verbose=False)
    theirs = a.uns["spatial_count"].reindex(columns=["A", "B"]).fillna(0)
    ours = spx.neighborhood_composition(obs, lab, radius_um=15, types=["A", "B"])
    common = theirs.index
    np.testing.assert_allclose(ours.loc[common].to_numpy(), theirs.to_numpy(), atol=1e-5)


def test_matches_scimap_spatial_distance(segregated):
    sm = import_scimap()
    obs, lab = segregated
    obs = obs[obs.imageid == "seg"]
    lab = lab.loc[obs.index].replace({"A": "Epithelial"})
    a = sm.tl.spatial_distance(_scimap_adata(obs, lab), verbose=False)
    theirs = a.uns["spatial_distance"]["Epithelial"] * 0.325
    ours = spx.distance_to_type(obs, lab)
    np.testing.assert_allclose(ours.loc[theirs.index], theirs, rtol=1e-5)
