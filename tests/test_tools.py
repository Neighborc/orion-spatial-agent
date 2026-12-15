"""Agent tools on a small hand-built ReferenceData with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from orion_agent.tools import ReferenceData, ToolError, Tools, _safe_eval

TYPES = ["CD8 T cell", "Epithelial", "Immune", "Macrophage"]


def make_data() -> ReferenceData:
    # S1: 10 cells at x = 0..9 (y = 0); S2: 4 cells.
    s1 = pd.DataFrame({"imageid": "S1", "x_um": np.arange(10.0), "y_um": 0.0,
                       "phenotype": ["Epithelial"] * 4 + ["CD8 T cell"] * 4 + ["Macrophage"] * 2,
                       "dist_to_epithelial_um": [1, 1, 1, 1, 1, 2, 30, 40, 5, 50.0],
                       "niche": [0] * 6 + [1] * 4})
    s2 = pd.DataFrame({"imageid": "S2", "x_um": [0.0, 1, 2, 3], "y_um": 0.0,
                       "phenotype": ["Epithelial", "Epithelial", "Immune", "CD8 T cell"],
                       "dist_to_epithelial_um": [1, 1, 2, 3.0], "niche": [0, 0, 1, 1]})
    cells = pd.concat([s1, s2], ignore_index=True)
    cells["phenotype"] = pd.Categorical(cells["phenotype"], categories=TYPES)
    enr = pd.DataFrame([("S1", "CD8 T cell", "Epithelial", 10, 20.0, 2.0, -5.0, -1.0, 0.005),
                        ("S1", "CD8 T cell", "CD8 T cell", 40, 10.0, 2.0, 15.0, 2.0, 0.005),
                        ("S1", "CD8 T cell", "Macrophage", 12, 12.0, 2.0, 0.0, 0.0, 1.0)],
                       columns=["imageid", "phenotype", "neighbor_phenotype", "observed",
                                "perm_mean", "perm_std", "zscore", "log2_ratio", "pvalue"])
    sens = pd.DataFrame({"imageid": "S1", "phenotype": "CD8 T cell", "n": 4, "fraction": 0.4,
                         "n_alt": [2, 6], "fraction_alt": [0.2, 0.6],
                         "alt_rule": ["ruleA", "ruleB"]})
    sens_inf = pd.DataFrame({"imageid": "S1", "phenotype": "CD8 T cell", "n": 4,
                             "median_dist_um": [16.0, 10.0], "q25_dist_um": 1.0,
                             "q75_dist_um": 30.0, "frac_within_20um": [0.5, 0.75],
                             "rule": ["per_marker (used)", "ruleA"]})
    return ReferenceData(
        cells=cells, enrichment=enr,
        niche_fractions=pd.DataFrame({"S1": [0.6, 0.4], "S2": [0.5, 0.5]},
                                     index=pd.Index([0, 1], name="niche")),
        niche_centroids=pd.DataFrame({"Epithelial": [0.9, 0.1], "CD8 T cell": [0.1, 0.6],
                                      "Macrophage": [0.0, 0.3]},
                                     index=pd.Index([0, 1], name="niche")),
        fraction_positive=pd.DataFrame({"imageid": "S1", "marker": "PD-L1",
                                        "frac_positive": [0.1, 0.3],
                                        "rule": ["per_marker (used)", "ruleA"]}),
        gates=pd.DataFrame({"S1": [6.5], "S2": [6.4]}, index=pd.Index(["PD-L1"], name="m")),
        sensitivity_composition=sens, sensitivity_infiltration=sens_inf,
        config={"spatial": {"interaction_radius_um": 20, "interaction_permutations": 199,
                            "niche_radius_um": 30}},
    )


@pytest.fixture
def tools() -> Tools:
    return Tools(make_data())


def test_composition_whole_slide_and_all(tools):
    r = tools.cell_type_composition("s1")
    assert r["n_cells"] == 10
    assert r["cell_types"]["CD8 T cell"] == {"n": 4, "fraction": 0.4}
    assert r["cell_types"]["Immune"] == {"n": 0, "fraction": 0.0}
    r = tools.cell_type_composition("all")
    assert r["n_cells"] == 14 and r["cell_types"]["Epithelial"]["n"] == 6


def test_composition_region(tools):
    r = tools.cell_type_composition("S1", 3.5, 7.5, -1, 1)   # x = 4..7: all CD8 T
    assert r["n_cells"] == 4 and r["cell_types"]["CD8 T cell"]["fraction"] == 1.0
    with pytest.raises(ToolError, match="all four"):
        tools.cell_type_composition("S1", 0, 5)
    with pytest.raises(ToolError, match="min < max"):
        tools.cell_type_composition("S1", 5, 1, 0, 1)


def test_distance_to_epithelium(tools):
    r = tools.distance_to_epithelium("S1", "cd8 t cell")
    assert r["n"] == 4 and r["median_um"] == 16.0          # median of 1, 2, 30, 40
    assert r["fraction_within"] == 0.5
    assert tools.distance_to_epithelium("S1", "CD8 T cell", 35)["fraction_within"] == 0.75
    with pytest.raises(ToolError):
        tools.distance_to_epithelium("S1", "Epithelial")
    assert tools.distance_to_epithelium("S2", "Macrophage")["n"] == 0


def test_unknown_names_list_valid_options(tools):
    with pytest.raises(ToolError, match=r"loaded slides: \['S1', 'S2'\]"):
        tools.distance_to_epithelium("CRC10", "CD8 T cell")
    with pytest.raises(ToolError, match="available"):
        tools.distance_to_epithelium("S1", "Treg")


def test_enrichment_and_ranking(tools):
    r = tools.neighborhood_enrichment("S1", "CD8 T cell", "Epithelial")
    assert r["log2_ratio"] == -1.0 and r["direction"] == "depleted"
    assert r["pvalue_floor"] == 0.005 and r["radius_um"] == 20
    order = [x["neighbor_type"] for x in
             tools.enrichment_ranking("S1", "CD8 T cell")["neighbors_by_log2_ratio"]]
    assert order == ["CD8 T cell", "Macrophage", "Epithelial"]


def test_niches_positivity_sensitivity(tools):
    n = tools.cellular_niches("S2")["niches"]
    assert n[0]["fraction_of_cells"] == 0.5
    assert list(n[1]["top_neighborhood_types"]) == ["CD8 T cell", "Macrophage", "Epithelial"]
    p = tools.marker_positivity("S1", "pd-l1")
    assert p["fraction_positive_by_rule"]["per_marker (used)"] == 0.1
    s = tools.gating_sensitivity("S1", "CD8 T cell")
    assert s["fold_change_by_alt_rule"] == {"ruleA": 0.5, "ruleB": 1.5}
    assert s["distance_to_epithelium_by_rule"]["ruleA"]["median_um"] == 10.0


def test_dataset_info_lists_limits(tools):
    info = tools.dataset_info()
    assert set(info["slides"]) == {"S1", "S2"}
    assert "Immune" not in info["cell_types"] and "Immune" in info["remainder_labels"]
    assert any("Treg" in s for s in info["limitations"])


def test_calculate_is_safe(tools):
    assert tools.calculate("0.0233 / 0.0333")["value"] == round(0.0233 / 0.0333, 6)
    assert _safe_eval("log2(8) + max(1, 2) * -1") == 1.0
    for bad in ("__import__('os')", "(1).__class__", "a + 1", "2 ** 1000", "open('x')"):
        with pytest.raises(ToolError):
            tools.calculate(bad)
