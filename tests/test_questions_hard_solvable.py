"""Every answerable hard question can be answered through the agent's tools, at the precision
the tools round to. Uses the real pipeline outputs, so it is skipped on a clean clone."""

from __future__ import annotations

from functools import cache

import pytest
import yaml

from orion_agent.config import REPO_ROOT
from orion_agent.evaluation import score_answer
from orion_agent.tools import CELLS_PATH, ReferenceData, Tools

pytestmark = pytest.mark.skipif(not CELLS_PATH.exists(),
                                reason="needs the reference pipeline outputs (data not in git)")
S = ["CRC01", "CRC02", "CRC03"]
IMMUNE = ["B cell", "CD4 T cell", "CD8 T cell", "Macrophage", "T cell", "Immune"]


@cache
def tools() -> Tools:
    return Tools(ReferenceData.load())


def tool_answers() -> dict:
    t = tools()

    def d(s, ct, w=20):
        return t.distance_to_epithelium(s, ct, w)

    def med(s, ct):
        return d(s, ct)["median_um"]

    def box(x0, y0):
        return t.cell_type_composition("CRC01", x0, x0 + 2000, y0, y0 + 2000)["cell_types"]

    comp = {s: t.cell_type_composition(s)["cell_types"] for s in S}
    gs = {s: t.gating_sensitivity(s, "CD8 T cell") for s in S}

    def rules(s):
        return {"used": gs[s]["fraction_used_rule"], **gs[s]["fraction_by_alt_rule"]}

    macro = {s: comp[s]["Macrophage"]["fraction"] for s in S}
    tiles = {f"x {x}-{x + 2000}, y {y}-{y + 2000}": box(x, y)["CD8 T cell"]["fraction"]
             for x in (8000, 10000) for y in (6000, 8000)}
    by_rule = gs["CRC03"]["distance_to_epithelium_by_rule"]
    niches = t.cellular_niches("CRC01")["niches"]
    cd8 = {s: d(s, "CD8 T cell") for s in S}
    return {
        "h_pool_cd8_within20": sum(cd8[s]["n"] * cd8[s]["fraction_within"] for s in S)
        / sum(cd8[s]["n"] for s in S),
        "h_pool_cd8_of_t": sum(comp[s]["CD8 T cell"]["n"] for s in S)
        / sum(comp[s][c]["n"] for s in S for c in ("CD4 T cell", "CD8 T cell", "T cell")),
        "h_immune_total_crc03": sum(comp["CRC03"][c]["fraction"] for c in IMMUNE),
        "h_hop_low_macro_cd8_within": d(min(macro, key=macro.get), "CD8 T cell")
        ["fraction_within"],
        "h_hop_gap_slide": max(S, key=lambda s: abs(med(s, "Macrophage") - med(s, "CD8 T cell"))),
        "h_hop_closest_type_crc01": max(["CD4 T cell", "CD8 T cell", "B cell", "Macrophage"],
                                        key=lambda c: d("CRC01", c, 10)["fraction_within"]),
        "h_pp_diff_within20": 100 * (cd8["CRC01"]["fraction_within"]
                                     - cd8["CRC03"]["fraction_within"]),
        "h_unit_macro_15um_crc03": d("CRC03", "Macrophage", 15)["fraction_within"],
        "h_unit_b_far_crc02": 1 - d("CRC02", "B cell", 100)["fraction_within"],
        "h_region_density": box(10000, 6000)["CD8 T cell"]["n"] / 4,
        "h_region_tiles": max(tiles, key=tiles.get),
        "h_premise_cd8_epi_crc03": t.neighborhood_enrichment("CRC03", "CD8 T cell", "Epithelial")
        ["log2_ratio"],
        "h_premise_cd8_max_crc03": comp["CRC03"]["CD8 T cell"]["fraction"],
        "h_enr_cd8_endo_pos": [s for s in S if t.neighborhood_enrichment(
            s, "CD8 T cell", "Endothelial")["log2_ratio"] > 0],
        "h_gating_cd8_top_rules": sum(all(rules("CRC01")[r] > rules(s)[r]
                                          for s in ("CRC02", "CRC03")) for r in rules("CRC01")),
        "h_gating_cd8_dist_fold_crc03": by_rule["gmm2_posterior"]["median_um"]
        / by_rule["per_marker (used)"]["median_um"],
        "h_niche_epi_top_crc01": sum(
            n["fraction_of_cells"] for n in niches
            if max(n["top_neighborhood_types"], key=n["top_neighborhood_types"].get)
            == "Epithelial"),
    }


def test_every_answerable_hard_question_is_solvable_with_the_tools():
    items = yaml.safe_load((REPO_ROOT / "eval" / "questions_hard.yaml").read_text("utf-8"))
    answerable = {q["id"] for q in items if not q.get("expect_decline")
                  and "paraphrase_of" not in q}
    got = tool_answers()
    assert set(got) == answerable
    by_id = {q["id"]: q for q in items}
    wrong = {k: (v, by_id[k]["reference"]) for k, v in got.items()
             if score_answer(by_id[k], {"declined": False, "value": v}).outcome != "correct"}
    assert not wrong


def test_pooling_trap_is_outside_tolerance():
    items = yaml.safe_load((REPO_ROOT / "eval" / "questions_hard.yaml").read_text("utf-8"))
    q = next(q for q in items if q["id"] == "h_pool_cd8_within20")
    mean = sum(tools().distance_to_epithelium(s, "CD8 T cell")["fraction_within"] for s in S) / 3
    assert score_answer(q, {"declined": False, "value": mean}).outcome == "incorrect"
