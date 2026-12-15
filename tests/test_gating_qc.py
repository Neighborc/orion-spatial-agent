import numpy as np
import pandas as pd
import pytest

from orion_agent.pipeline import gating_qc


def test_positivity_uses_each_slides_gate(two_slides):
    adata, _ = two_slides
    gates = pd.DataFrame({"S1": [7.0], "S2": [100.0]}, index=pd.Index(["CD45"], name="markers"))
    pos = gating_qc.positivity(adata, gates)
    s2 = (adata.obs.imageid == "S2").to_numpy()
    assert not pos.loc[s2, "CD45"].any()
    raw = np.log1p(np.asarray(adata[~s2, "CD45"].X).ravel())
    np.testing.assert_array_equal(pos.loc[~s2, "CD45"].to_numpy(), raw >= 7.0)


def test_lineage_consistency_and_score():
    pos = pd.DataFrame({"A": [1, 1, 1, 1, 0, 0], "B": [1, 1, 1, 0, 1, 0], "C": [0, 0, 0, 1, 1, 1]},
                       dtype=bool)
    ids = pd.Series(["s"] * 6)
    lc = gating_qc.lineage_consistency(pos, ids, [["A", "B", "high"], ["A", "C", "low"]])
    assert lc.set_index("then").loc["B", "p"] == pytest.approx(0.75)
    assert lc.set_index("then").loc["C", "p"] == pytest.approx(0.25)
    assert (lc.n_given == 4).all()
    assert gating_qc.consistency_score(lc).loc["s"] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        gating_qc.lineage_consistency(pos, ids, [["A", "B", "maybe"]])


def test_true_gates_are_lineage_consistent(two_slides):
    """On synthetic data with exclusive lineages, gates between the modes score ~1."""
    adata, _ = two_slides
    markers = ["CD45", "CD3e", "CD8a", "CD20", "Pan-CK"]
    gates = pd.DataFrame({s: [6.5] * len(markers) for s in ["S1", "S2"]},
                         index=pd.Index(markers, name="markers"))
    pos = gating_qc.positivity(adata, gates)
    lc = gating_qc.lineage_consistency(pos, adata.obs.imageid, [
        ["CD8a", "CD3e", "high"], ["CD20", "CD45", "high"], ["CD20", "CD3e", "low"],
        ["Pan-CK", "CD45", "low"]])
    assert (gating_qc.consistency_score(lc) > 0.99).all()


def test_gate_stability_shape_and_spread(two_slides):
    adata, _ = two_slides
    stab = gating_qc.gate_stability(adata, {"CD45": "gmm2_posterior", "CD8a": "gmm_midpoint_top2"},
                                    n_components=3, fit_subsample=2000, n_reps=3, seed=0)
    assert len(stab) == 4 and set(stab.imageid) == {"S1", "S2"}
    assert (stab.gate_min <= stab.gate_mean).all() and (stab.gate_mean <= stab.gate_max).all()
    assert (stab.gate_sd < 0.2).all()          # well-separated synthetic modes: stable gates
