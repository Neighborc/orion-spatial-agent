import numpy as np
import pandas as pd
import pytest

from orion_agent.config import load_config, repo_path
from orion_agent.pipeline import phenotype as ph


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def phenotyped(two_slides, cfg):
    adata, truth = two_slides
    workflow = pd.read_csv(repo_path(cfg["gating"]["workflow"]))
    gcfg = dict(cfg["gating"], fit_subsample=5000)
    labels, gates, scaled = ph.run_phenotyping(adata, gcfg, workflow, seed=0)
    return adata, truth, labels, gates, scaled


def test_gmm_gate_lies_between_modes():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(5.3, 0.15, 8000), rng.normal(7.8, 0.3, 2000)])
    g = ph.gmm_gate(v, n_components=3, seed=0)
    assert 5.6 < g < 7.6
    assert g == ph.gmm_gate(v, n_components=3, seed=0)  # deterministic


def test_gates_table_shape(phenotyped, cfg):
    _, _, _, gates, _ = phenotyped
    assert list(gates.columns) == ["S1", "S2"]
    assert list(gates.index) == cfg["gating"]["markers"]
    assert gates.notna().all().all()


def test_rescale_positivity_matches_gate(phenotyped):
    """scimap's rescaled value >= 0.5 iff log1p(raw) >= our recorded gate (up to ties at the gate)."""
    adata, _, _, gates, scaled = phenotyped
    for s in ["S1", "S2"]:
        m = (adata.obs.imageid == s).to_numpy()
        for marker in ["CD45", "Pan-CK", "CD8a", "FOXP3"]:
            raw = np.log1p(np.asarray(adata[m, marker].X).ravel())
            pos_scaled = np.asarray(scaled[m, marker].X).ravel() >= 0.5
            pos_gate = raw >= gates.loc[marker, s]
            assert (pos_scaled != pos_gate).sum() <= 1


def test_phenotypes_recover_truth(phenotyped):
    _, truth, labels, _, _ = phenotyped
    # Treg is merged into CD4 T cells (FOXP3 calls are unreliable on Orion-CRC; DESIGN.md), so
    # FOXP3+ CD4 T cells must come out as "CD4 T cell".
    expected = truth.replace({"Treg": "CD4 T cell"})
    acc = (labels.loc[truth.index] == expected).mean()
    assert acc > 0.97, pd.crosstab(expected, labels.loc[truth.index])
    assert "Treg" not in set(labels)
    # the hierarchy reaches its deepest level (Immune -> T cell -> CD4 / CD8)
    assert ((truth == "CD8 T cell") & (labels == "CD8 T cell")).sum() > 0.9 * (truth == "CD8 T cell").sum()


def test_composition_sums_to_one(phenotyped):
    adata, _, labels, _, _ = phenotyped
    comp = ph.composition(labels, adata.obs.imageid)
    np.testing.assert_allclose(comp.groupby("imageid")["fraction"].sum(), 1.0)
    assert comp["n"].sum() == adata.n_obs


def _bimodal(pos_frac, seed=0, n=10_000):
    rng = np.random.default_rng(seed)
    k = int(n * pos_frac)
    return np.concatenate([rng.normal(5.3, 0.15, n - k), rng.normal(7.8, 0.3, k)])


@pytest.mark.parametrize("pos_frac", [0.05, 0.2, 0.5, 0.7])
def test_posterior_gate_separates_modes(pos_frac):
    g = ph.gmm2_posterior_gate(_bimodal(pos_frac), seed=0)
    assert 5.8 < g < 7.2


def test_scimap_rule_splits_large_positive_population():
    """Documents why gmm2_posterior is the default: with 50% positives, the 3-component
    midpoint rule puts the gate inside the positive mode and calls many positives negative."""
    v = _bimodal(0.5)
    called_pos = (v >= ph.gmm_gate(v, n_components=3, seed=0)).mean()
    assert called_pos < 0.4
    assert abs((v >= ph.gmm2_posterior_gate(v, seed=0)).mean() - 0.5) < 0.01


def test_unknown_gate_method():
    with pytest.raises(ValueError):
        ph.gate(np.arange(100.0), "nope", 3, 0)


@pytest.mark.parametrize("pos_frac", [0.05, 0.5])
def test_fdr_gate_controls_background_share(pos_frac):
    v = _bimodal(pos_frac)
    g = ph.gmm2_fdr_gate(v, seed=0, target_fdr=0.05)
    called = v >= g
    truly_bg = np.arange(len(v)) < len(v) - int(len(v) * pos_frac)
    assert (called & truly_bg).sum() / called.sum() <= 0.06
    assert ph.gmm2_fdr_gate(v, seed=0, target_fdr=0.01) >= g   # stricter target, higher gate


def test_marker_methods_overrides():
    cfg = {"markers": ["A", "B"], "method": "gmm_midpoint_top2",
           "method_overrides": {"B": "gmm2_posterior"}}
    assert ph.marker_methods(cfg) == {"A": "gmm_midpoint_top2", "B": "gmm2_posterior"}
    with pytest.raises(ValueError, match="not gated"):
        ph.marker_methods(dict(cfg, method_overrides={"C": "gmm2_fdr"}))
