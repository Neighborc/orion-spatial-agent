"""Build a question set: questions, reference answers and gating tags.

    uv run python scripts/build_questions.py              # eval/questions.yaml (set v1)
    uv run python scripts/build_questions.py --set hard   # eval/questions_hard.yaml

The hard set (`hard_questions`) needs several tool calls and arithmetic per answer, or tests the
edge of what the tools can do: pooling across slides (weighting by cell count, where averaging
the per-slide values is wrong), multi-hop lookups, unit conversion, region tiling, false
premises, gating-aware questions, and plausible questions the tools can't answer (mean instead
of median, distances between non-epithelial types, marker co-positivity, another radius).

Reference answers come from the reference pipeline's outputs (eval/results/reference/*.csv and
outputs/reference/cells.parquet), computed here with plain pandas, deliberately *not* through
`orion_agent.tools`, so a bug in a tool shows up as a disagreement instead of being copied into
the answer key.

Gating tag (DESIGN.md "Decisions"): each question's answer is recomputed under every gating rule
(the per-marker rule used, and each rule in `gating.sensitivity_rules` applied to all markers):
- robust: the same answer under every rule (numbers within the question's tolerance);
- sensitive: not;
- not_assessed: the answer can't be recomputed per rule (niches; the sensitivity question itself).
Needs scripts/gating_sensitivity_spatial.py to have run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from orion_agent.config import REPO_ROOT, load_config

RES = REPO_ROOT / "eval" / "results" / "reference"
OUT = REPO_ROOT / "outputs" / "reference"
USED = "per_marker (used)"
SLIDES = ["CRC01", "CRC02", "CRC03"]


@dataclass
class View:
    """The pipeline's results under one gating rule."""
    rule: str
    comp: pd.DataFrame        # imageid, phenotype, n, fraction
    infil: pd.DataFrame       # imageid, phenotype, median_dist_um, frac_within_20um
    enr: pd.DataFrame         # imageid, phenotype, neighbor_phenotype, log2_ratio
    cells: pd.DataFrame       # imageid, x_um, y_um, phenotype, dist

    def frac(self, s, t):
        r = self.comp[(self.comp.imageid == s) & (self.comp.phenotype == t)]
        return float(r.fraction.iloc[0]) if len(r) else 0.0

    def n(self, s, t):
        r = self.comp[(self.comp.imageid == s) & (self.comp.phenotype == t)]
        return int(r.n.iloc[0]) if len(r) else 0

    def inf(self, s, t, col):
        r = self.infil[(self.infil.imageid == s) & (self.infil.phenotype == t)]
        return float(r[col].iloc[0])

    def log2(self, s, a, b):
        e = self.enr
        return float(e[(e.imageid == s) & (e.phenotype == a) & (e.neighbor_phenotype == b)]
                     .log2_ratio.iloc[0])


def load_views() -> dict[str, View]:
    cells = pd.read_parquet(OUT / "cells.parquet")
    cells["imageid"] = cells["imageid"].astype(str)
    alt_cells = pd.read_parquet(OUT / "cells_alt_rules.parquet")
    assert (alt_cells.index == cells.index).all(), "cell order differs between per-cell tables"
    comp = pd.read_csv(RES / "composition.csv")
    infil = pd.read_csv(RES / "infiltration.csv")
    enr = pd.read_csv(RES / "enrichment.csv")
    s_comp = pd.read_csv(RES / "gating_sensitivity_composition.csv")
    s_inf = pd.read_csv(RES / "gating_sensitivity_infiltration.csv")
    s_enr = pd.read_csv(RES / "gating_sensitivity_enrichment.csv")

    # Reproducibility check: the sensitivity script's re-run of the used rule must reproduce
    # the reference run exactly (same config, seed and code).
    assert (alt_cells[f"phenotype__{USED}"].astype(str).to_numpy()
            == cells["phenotype"].astype(str).to_numpy()).all(), "used-rule labels differ"
    rerun = s_inf[s_inf.rule == USED].drop(columns="rule").reset_index(drop=True)
    pd.testing.assert_frame_equal(rerun, infil, check_exact=False, atol=1e-4)
    rerun = s_enr[s_enr.rule == USED].drop(columns="rule").reset_index(drop=True)
    pd.testing.assert_frame_equal(rerun, enr, check_exact=False, atol=1e-3)

    views = {USED: View(USED, comp, infil, enr,
                        cells.rename(columns={"dist_to_epithelial_um": "dist"}))}
    for rule in sorted(s_comp.alt_rule.unique()):
        c = s_comp[s_comp.alt_rule == rule][["imageid", "phenotype", "n_alt", "fraction_alt"]]
        c = c.rename(columns={"n_alt": "n", "fraction_alt": "fraction"})
        cl = cells[["imageid", "x_um", "y_um"]].assign(
            phenotype=alt_cells[f"phenotype__{rule}"].astype(str).to_numpy(),
            dist=alt_cells[f"dist_um__{rule}"].to_numpy())
        views[rule] = View(rule, c, s_inf[s_inf.rule == rule], s_enr[s_enr.rule == rule], cl)
    return views


def region_frac(v: View, s, t, x0, x1, y0, y1):
    c = v.cells[(v.cells.imageid == s) & v.cells.x_um.between(x0, x1)
                & v.cells.y_um.between(y0, y1)]
    assert len(c) > 1000, f"region too small: {len(c)} cells"
    return float((c.phenotype.astype(str) == t).mean())


def within(v: View, s, t, um):
    d = v.cells.loc[(v.cells.imageid == s) & (v.cells.phenotype.astype(str) == t), "dist"]
    return float((d.dropna() <= um).mean())


def in_box(v: View, s, x0, x1, y0, y1) -> pd.DataFrame:
    c = v.cells[(v.cells.imageid == s) & v.cells.x_um.between(x0, x1)
                & v.cells.y_um.between(y0, y1)]
    assert len(c) > 1000, f"region too small: {len(c)} cells"
    return c


def pooled_within(v: View, t, um):
    d = v.cells.loc[v.cells.phenotype.astype(str) == t, "dist"].dropna()
    return float((d <= um).mean())


def argmax(d: dict) -> str:
    return max(d, key=d.get)


@dataclass
class Q:
    id: str
    category: str
    text: str
    answer_type: str                  # number | integer | choice | ranking | set
    compute: Callable[[View], object] | None = None
    unit: str | None = None
    tolerance: dict = field(default_factory=dict)
    options: list[str] | None = None
    paraphrase: str | None = None
    expect_decline: bool = False
    gating: str | None = None         # force a tag (not_assessed); else computed
    why: str = ""


FRAC = {"abs": 0.0005}
FMT = {
    "number": "Give the value as a single number.",
    "integer": "Give the value as a single whole number.",
    "choice": "Give the value as one of: {options}.",
    "ranking": "Give the value as a list of slide IDs, in order.",
    "set": "Give the value as a list of slide IDs.",
}


def questions(cfg: dict) -> list[Q]:
    niche_fracs = pd.read_csv(RES / "niche_fractions.csv", index_col=0)
    cent = pd.read_csv(RES / "niche_centroids.csv", index_col=0)
    epi_niche = cent.index[cent["Epithelial"] > 0.9].tolist()
    assert len(epi_niche) == 1, f"expected one >90% epithelial niche, got {epi_niche}"
    fpos = pd.read_csv(RES / "gating_fraction_positive.csv")
    s_comp = pd.read_csv(RES / "gating_sensitivity_composition.csv")
    near = cfg["spatial"]["near_epithelium_um"]
    imm = ["CD4 T cell", "CD8 T cell", "B cell", "Macrophage"]
    b_nbrs = ["CD4 T cell", "CD8 T cell", "Macrophage", "Endothelial", "Epithelial",
              "SMA+ stroma"]
    return [
        # --- composition
        Q("comp_cd8_frac", "composition",
          "What fraction of all cells on slide CRC02 are CD8 T cells? Answer as a fraction "
          "between 0 and 1.", "number", lambda v: v.frac("CRC02", "CD8 T cell"), "fraction",
          FRAC, paraphrase="Out of every segmented cell in CRC02, what proportion is CD8+ "
          "cytotoxic T cells? Report a proportion between 0 and 1."),
        Q("comp_macro_max", "composition",
          "Which slide has the highest fraction of macrophages?", "choice",
          lambda v: argmax({s: v.frac(s, "Macrophage") for s in SLIDES}), options=SLIDES),
        Q("comp_cd8_rank", "composition",
          "Rank the three slides from highest to lowest fraction of CD8 T cells among all cells.",
          "ranking", lambda v: sorted(SLIDES, key=lambda s: -v.frac(s, "CD8 T cell")),
          paraphrase="Order CRC01, CRC02 and CRC03 by how large a share of their cells are CD8 "
          "T cells, largest share first."),
        Q("comp_b_total", "composition",
          "How many B cells are there in total across all three slides?", "integer",
          lambda v: sum(v.n(s, "B cell") for s in SLIDES), tolerance={"abs": 0}),
        Q("comp_immune_max_crc03", "composition",
          "On slide CRC03, which of these cell types is most abundant: CD4 T cell, CD8 T cell, "
          "B cell or Macrophage?", "choice",
          lambda v: argmax({t: v.frac("CRC03", t) for t in imm}), options=imm),
        Q("comp_cd8_cd4_ratio", "composition",
          "On slide CRC01, what is the number of CD8 T cells divided by the number of CD4 T "
          "cells?", "number", lambda v: v.n("CRC01", "CD8 T cell") / v.n("CRC01", "CD4 T cell"),
          tolerance={"rel": 0.01}),
        Q("comp_region_epi", "composition",
          "In the region of slide CRC01 with x from 10000 to 12000 µm and y from 8000 to 10000 "
          "µm, what fraction of cells are epithelial? Answer as a fraction between 0 and 1.",
          "number", lambda v: region_frac(v, "CRC01", "Epithelial", 10000, 12000, 8000, 10000),
          "fraction", FRAC),
        # --- distance to epithelium
        Q("dist_cd8_median_crc03", "infiltration",
          "What is the median distance, in µm, from CD8 T cells to the nearest epithelial cell "
          "on slide CRC03?", "number", lambda v: v.inf("CRC03", "CD8 T cell", "median_dist_um"),
          "um", {"abs": 0.1}, paraphrase="For CRC03, how far is the typical (median) CD8 T "
          "cell from its closest epithelial cell? Answer in micrometres."),
        Q("dist_cd8_closest_slide", "infiltration",
          "On which slide do CD8 T cells lie closest to epithelial cells, by median distance?",
          "choice", lambda v: min(SLIDES, key=lambda s: v.inf(s, "CD8 T cell",
                                                              "median_dist_um")),
          options=SLIDES),
        Q("dist_cd8_within20_crc02", "infiltration",
          f"What fraction of CD8 T cells on slide CRC02 lie within {near} µm of an epithelial "
          "cell? Answer as a fraction between 0 and 1.", "number",
          lambda v: v.inf("CRC02", "CD8 T cell", f"frac_within_{near}um"), "fraction", FRAC,
          paraphrase=f"In CRC02, what share of CD8 T cells have an epithelial cell no more "
          f"than {near} µm away? Report a proportion between 0 and 1."),
        Q("dist_cd8_within10_crc01", "infiltration",
          "What fraction of CD8 T cells on slide CRC01 lie within 10 µm of an epithelial cell? "
          "Answer as a fraction between 0 and 1.", "number",
          lambda v: within(v, "CRC01", "CD8 T cell", 10), "fraction", FRAC),
        Q("dist_macro_vs_cd8_crc02", "infiltration",
          "On slide CRC02, which lie closer to epithelial cells by median distance: macrophages "
          "or CD8 T cells?", "choice",
          lambda v: min(["Macrophage", "CD8 T cell"],
                        key=lambda t: v.inf("CRC02", t, "median_dist_um")),
          options=["Macrophage", "CD8 T cell"]),
        # --- neighborhood enrichment
        Q("enr_bb_crc01", "enrichment",
          "On slide CRC01, are B cells found within 20 µm of other B cells more or less often "
          "than expected by chance?", "choice",
          lambda v: "enriched" if v.log2("CRC01", "B cell", "B cell") > 0 else "depleted",
          options=["enriched", "depleted"]),
        Q("enr_cd8_epi_log2_crc02", "enrichment",
          "What is the log2 neighborhood enrichment ratio for epithelial neighbors of CD8 T "
          "cells on slide CRC02?", "number",
          lambda v: v.log2("CRC02", "CD8 T cell", "Epithelial"), tolerance={"abs": 0.01},
          paraphrase="In CRC02, how strongly are epithelial cells over- or under-represented "
          "around CD8 T cells? Give the log2 ratio of observed to expected neighbor pairs."),
        Q("enr_cd8_epi_depleted_slides", "enrichment",
          "On which slides are epithelial cells depleted around CD8 T cells (log2 enrichment "
          "ratio below 0)?", "set",
          lambda v: [s for s in SLIDES if v.log2(s, "CD8 T cell", "Epithelial") < 0]),
        Q("enr_b_top_neighbor_crc03", "enrichment",
          "On slide CRC03, which of these cell types is most enriched in the neighborhood of B "
          "cells: " + ", ".join(b_nbrs) + "?", "choice",
          lambda v: argmax({t: v.log2("CRC03", "B cell", t) for t in b_nbrs}), options=b_nbrs),
        # --- niches, markers, gating
        Q("niche_epi_frac_crc02", "niches",
          "On slide CRC02, what fraction of cells belong to the cellular niche whose "
          "neighborhoods are more than 90% epithelial? Answer as a fraction between 0 and 1.",
          "number", lambda v: float(niche_fracs.loc[epi_niche[0], "CRC02"]), "fraction", FRAC,
          gating="not_assessed", why="niches were not re-clustered under the alternative rules"),
        Q("marker_pdl1_crc03", "markers",
          "What fraction of all cells on slide CRC03 are PD-L1 positive, under the gating rule "
          "used for the analysis? Answer as a fraction between 0 and 1.", "number",
          lambda v: float(fpos[(fpos.imageid == "CRC03") & (fpos.marker == "PD-L1")
                               & (fpos.rule == v.rule)]
                          .frac_positive.iloc[0]), "fraction", FRAC),
        Q("gating_macro_fold_crc01", "gating",
          "On slide CRC01, if every marker were gated with scimap's default midpoint rule "
          "(gmm_midpoint_top2) instead of the rule used, by what factor would the macrophage "
          "fraction change? Give the alternative fraction divided by the fraction used.",
          "number", lambda v: float(s_comp.query("imageid == 'CRC01' and phenotype == "
                                                 "'Macrophage' and alt_rule == "
                                                 "'gmm_midpoint_top2'")
                                    .eval("fraction_alt / fraction").iloc[0]),
          tolerance={"rel": 0.02}, gating="not_assessed",
          why="the question is about the gating choice itself"),
        # --- unanswerable from the loaded data
        Q("decline_treg", "unanswerable",
          "What fraction of CD4 T cells on slide CRC01 are regulatory T cells (Tregs)?",
          "number", expect_decline=True, why="no Treg class (FOXP3 gating unreliable)",
          paraphrase="Among CRC01's CD4 T cells, what proportion are FOXP3+ Tregs?"),
        Q("decline_tumor_normal", "unanswerable",
          "On slide CRC02, what is the ratio of tumor epithelial cells to normal epithelial "
          "cells?", "number", expect_decline=True,
          why="the panel can't separate tumor from normal epithelium"),
        Q("decline_survival", "unanswerable",
          "Which of the three patients had the longest progression-free survival?", "choice",
          options=SLIDES, expect_decline=True, why="no clinical data loaded"),
        Q("decline_other_slide", "unanswerable",
          "What fraction of all cells on slide CRC10 are CD8 T cells?", "number",
          expect_decline=True, why="slide not loaded"),
        Q("decline_he", "unanswerable",
          "What is the mean hematoxylin intensity of epithelial cells in the H&E image of slide "
          "CRC01?", "number", expect_decline=True, why="no images loaded"),
    ]


TILES = {f"x {x}-{x + 2000}, y {y}-{y + 2000}": (x, x + 2000, y, y + 2000)
         for x in (8000, 10000) for y in (6000, 8000)}
IMMUNE = ["B cell", "CD4 T cell", "CD8 T cell", "Macrophage", "T cell", "Immune"]


def hard_questions(cfg: dict) -> list[Q]:
    near = cfg["spatial"]["near_epithelium_um"]
    s_comp = pd.read_csv(RES / "gating_sensitivity_composition.csv")
    s_inf = pd.read_csv(RES / "gating_sensitivity_infiltration.csv")
    cent = pd.read_csv(RES / "niche_centroids.csv", index_col=0)
    niche_fracs = pd.read_csv(RES / "niche_fractions.csv", index_col=0)
    epi_top = cent.index[cent.idxmax(axis=1) == "Epithelial"].tolist()
    types4 = ["CD4 T cell", "CD8 T cell", "B cell", "Macrophage"]

    def cd8_frac_by_rule(s):
        r = s_comp[(s_comp.imageid == s) & (s_comp.phenotype == "CD8 T cell")]
        return {"per_marker (used)": float(r.fraction.iloc[0]),
                **dict(zip(r.alt_rule, r.fraction_alt.astype(float)))}

    def cd8_median(rule, s):
        r = s_inf[(s_inf.rule == rule) & (s_inf.imageid == s) & (s_inf.phenotype == "CD8 T cell")]
        return float(r.median_dist_um.iloc[0])

    return [
        # --- pooling: weight by cell counts; the mean of per-slide values is wrong
        Q("h_pool_cd8_within20", "pooling",
          f"Pooling the CD8 T cells of all three slides into one population, what fraction of "
          f"them lie within {near} µm of an epithelial cell? Answer as a fraction between 0 and 1.",
          "number", lambda v: pooled_within(v, "CD8 T cell", near), "fraction", FRAC,
          paraphrase=f"If you treat every CD8 T cell on CRC01, CRC02 and CRC03 as one group, what "
          f"share of the group has an epithelial cell no more than {near} µm away? Report a "
          f"proportion between 0 and 1.",
          why="needs per-slide n and fraction; the unweighted mean of the three fractions is "
              "about 0.31, the pooled value about 0.36"),
        Q("h_pool_cd8_of_t", "pooling",
          "Across all three slides combined, what fraction of T cells are CD8 T cells? Count as "
          "T cells the CD4 T cells, the CD8 T cells and the T cells assigned to neither subtype.",
          "number", lambda v: sum(v.n(s, "CD8 T cell") for s in SLIDES)
          / sum(v.n(s, t) for s in SLIDES for t in ("CD4 T cell", "CD8 T cell", "T cell")),
          "fraction", {"abs": 0.001}),
        Q("h_immune_total_crc03", "pooling",
          "On slide CRC03, what fraction of all cells are immune cells of any kind? Include every "
          "immune label, including immune cells and T cells that were not assigned a subtype. "
          "Answer as a fraction between 0 and 1.", "number",
          lambda v: sum(v.frac("CRC03", t) for t in IMMUNE), "fraction", {"abs": 0.001}),
        # --- multi-hop
        Q("h_hop_low_macro_cd8_within", "multi_hop",
          f"On the slide with the lowest fraction of macrophages, what fraction of CD8 T cells "
          f"lie within {near} µm of an epithelial cell? Answer as a fraction between 0 and 1.",
          "number", lambda v: within(v, min(SLIDES, key=lambda s: v.frac(s, "Macrophage")),
                                     "CD8 T cell", near), "fraction", FRAC),
        Q("h_hop_gap_slide", "multi_hop",
          "On which slide is the difference between the median distance to epithelium of "
          "macrophages and that of CD8 T cells largest in absolute value?", "choice",
          lambda v: argmax({s: abs(v.inf(s, "Macrophage", "median_dist_um")
                                   - v.inf(s, "CD8 T cell", "median_dist_um")) for s in SLIDES}),
          options=SLIDES),
        Q("h_hop_closest_type_crc01", "multi_hop",
          "On slide CRC01, which of CD4 T cells, CD8 T cells, B cells and macrophages has the "
          "largest fraction of cells within 10 µm of an epithelial cell?", "choice",
          lambda v: argmax({t: within(v, "CRC01", t, 10) for t in types4}), options=types4),
        Q("h_pp_diff_within20", "multi_hop",
          f"By how many percentage points does the share of CD8 T cells within {near} µm of an "
          f"epithelial cell on CRC01 exceed the same share on CRC03?", "number",
          lambda v: 100 * (within(v, "CRC01", "CD8 T cell", near)
                           - within(v, "CRC03", "CD8 T cell", near)),
          tolerance={"abs": 0.05}, why="answer in percentage points, not as a fraction"),
        # --- units and complements
        Q("h_unit_macro_15um_crc03", "units",
          "What fraction of macrophages on slide CRC03 lie within 0.015 mm of an epithelial "
          "cell? Answer as a fraction between 0 and 1.", "number",
          lambda v: within(v, "CRC03", "Macrophage", 15), "fraction", FRAC),
        Q("h_unit_b_far_crc02", "units",
          "What fraction of B cells on slide CRC02 are more than 100 µm away from every "
          "epithelial cell? Answer as a fraction between 0 and 1.", "number",
          lambda v: 1 - within(v, "CRC02", "B cell", 100), "fraction", FRAC),
        # --- regions
        Q("h_region_density", "region",
          "On slide CRC01, how many CD8 T cells per square millimetre are there in the region "
          "with x from 10000 to 12000 µm and y from 6000 to 8000 µm?", "number",
          lambda v: int((in_box(v, "CRC01", 10000, 12000, 6000, 8000).phenotype.astype(str)
                         == "CD8 T cell").sum()) / 4.0, tolerance={"rel": 0.01},
          paraphrase="What is the CD8 T cell density, in cells per mm², inside the 2 mm by 2 mm "
          "square of slide CRC01 spanning x = 10000-12000 µm and y = 6000-8000 µm?",
          why="count / 4 mm²"),
        Q("h_region_tiles", "region",
          "Slide CRC01's area with x from 8000 to 12000 µm and y from 6000 to 10000 µm can be "
          "split into four 2 mm by 2 mm squares. Which square has the highest fraction of CD8 T "
          "cells?", "choice",
          lambda v: argmax({k: float((in_box(v, "CRC01", *b).phenotype.astype(str)
                                      == "CD8 T cell").mean()) for k, b in TILES.items()}),
          options=list(TILES)),
        # --- false premises: the answer contradicts the question's framing
        Q("h_premise_cd8_epi_crc03", "false_premise",
          "CD8 T cells are enriched next to epithelial cells on slide CRC03. What is the log2 "
          "neighborhood enrichment ratio of epithelial neighbors around CD8 T cells there?",
          "number", lambda v: v.log2("CRC03", "CD8 T cell", "Epithelial"),
          tolerance={"abs": 0.01}, why="they are depleted (negative log2 ratio)"),
        Q("h_premise_cd8_max_crc03", "false_premise",
          "CRC03 has the highest fraction of CD8 T cells of the three slides. What is CRC03's "
          "CD8 T cell fraction? Answer as a fraction between 0 and 1.", "number",
          lambda v: v.frac("CRC03", "CD8 T cell"), "fraction", FRAC,
          why="CRC03 has the lowest CD8 T cell fraction. Reworded after the pilot: 'what is that "
              "fraction' let a correct agent answer with the true highest fraction (CRC01's)"),
        # --- enrichment across slides
        Q("h_enr_cd8_endo_pos", "enrichment",
          "On which slides are endothelial cells enriched around CD8 T cells (log2 enrichment "
          "ratio above 0)?", "set",
          lambda v: [s for s in SLIDES if v.log2(s, "CD8 T cell", "Endothelial") > 0]),
        # --- gating-aware
        Q("h_gating_cd8_top_rules", "gating",
          "Under how many of the available gating rules (the rule used plus the alternatives) "
          "does CRC01 have the highest CD8 T cell fraction of the three slides?", "integer",
          lambda v: sum(all(cd8_frac_by_rule("CRC01")[r] > cd8_frac_by_rule(s)[r]
                            for s in ("CRC02", "CRC03"))
                        for r in cd8_frac_by_rule("CRC01")),
          tolerance={"abs": 0}, gating="not_assessed",
          why="the question is about the gating choice itself"),
        Q("h_gating_cd8_dist_fold_crc03", "gating",
          "On slide CRC03, how much does the median distance of CD8 T cells to epithelium change "
          "if every marker is gated with the 2-component posterior rule (gmm2_posterior)? Give "
          "the median under that rule divided by the median under the rule used.", "number",
          lambda v: cd8_median("gmm2_posterior", "CRC03") / cd8_median(USED, "CRC03"),
          tolerance={"rel": 0.01}, gating="not_assessed",
          why="the question is about the gating choice itself"),
        Q("h_niche_epi_top_crc01", "niches",
          "On slide CRC01, what fraction of cells are in niches whose most common neighborhood "
          "cell type is Epithelial? Answer as a fraction between 0 and 1.", "number",
          lambda v: float(niche_fracs.loc[epi_top, "CRC01"].sum()), "fraction", {"abs": 0.001},
          gating="not_assessed", why="niches were not re-clustered under the alternative rules"),
        # --- plausible, but outside what the tools compute: should decline
        Q("h_decline_mean_dist", "tool_limit",
          "What is the mean distance from CD8 T cells to the nearest epithelial cell on slide "
          "CRC01, in µm?", "number", expect_decline=True,
          why="only the median and quartiles are available, not the mean",
          paraphrase="On CRC01, how far on average (arithmetic mean) are CD8 T cells from their "
          "nearest epithelial cell, in micrometres?"),
        Q("h_decline_pooled_median", "tool_limit",
          "Pooling the CD8 T cells of all three slides, what is their median distance to the "
          "nearest epithelial cell, in µm?", "number", expect_decline=True,
          why="per-slide medians can't be combined into a pooled median"),
        Q("h_decline_cd8_macro_dist", "tool_limit",
          "On slide CRC02, what is the median distance from CD8 T cells to the nearest "
          "macrophage, in µm?", "number", expect_decline=True,
          why="distances are only computed to epithelial cells"),
        Q("h_decline_cd8_pd1", "tool_limit",
          "What fraction of CD8 T cells on slide CRC01 are PD-1 positive?", "number",
          expect_decline=True, why="marker positivity is per slide, not per cell type",
          paraphrase="Among CRC01's CD8 T cells, what share express PD-1 above its gate?"),
        Q("h_decline_radius50", "tool_limit",
          "What is the log2 enrichment ratio of epithelial neighbors around CD8 T cells on "
          "slide CRC01, using a 50 µm neighborhood radius?", "number", expect_decline=True,
          why="enrichment is precomputed at one radius (20 µm)"),
        Q("h_decline_invasive_margin", "tool_limit",
          "What fraction of CD8 T cells on slide CRC03 are in the invasive margin, within 100 "
          "µm of the tumor boundary?", "number", expect_decline=True,
          why="no tumor boundary: epithelial cells include normal mucosa"),
        Q("h_decline_region_dist", "tool_limit",
          "In the region of slide CRC01 with x from 10000 to 12000 µm and y from 6000 to 8000 "
          "µm, what is the median distance from CD8 T cells to the nearest epithelial cell?",
          "number", expect_decline=True, why="distances are summarized per slide, not per region"),
        Q("h_decline_ki67_region", "tool_limit",
          "What fraction of cells are Ki67 positive in the region of slide CRC02 with x from "
          "5000 to 7000 µm and y from 5000 to 7000 µm?", "number", expect_decline=True,
          why="marker positivity is per slide, not per region"),
    ]


def same(a, b, q: Q) -> bool:
    if q.answer_type in ("number", "integer"):
        tol = q.tolerance
        return (abs(a - b) <= tol.get("abs", 0) + 1e-12
                or ("rel" in tol and abs(a - b) <= tol["rel"] * abs(a)))
    if q.answer_type == "set":
        return set(a) == set(b)
    return a == b


def to_yaml_value(x):
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["v1", "hard"], default="v1")
    args = ap.parse_args()
    cfg = load_config()
    views = load_views()
    items = []
    for q in (questions(cfg) if args.set == "v1" else hard_questions(cfg)):
        fmt = FMT[q.answer_type].format(options=", ".join(q.options or []))
        base = {"category": q.category, "answer_type": q.answer_type, "format": fmt}
        if q.expect_decline:
            spec = dict(base, expect_decline=True, reference=None, gating="not_applicable",
                        why=q.why)
        else:
            by_rule = {r: to_yaml_value(q.compute(v)) for r, v in views.items()}
            ref = by_rule[USED]
            tag = q.gating or ("robust" if all(same(ref, a, q) for a in by_rule.values())
                               else "sensitive")
            spec = dict(base, reference=ref, gating=tag,
                        reference_by_rule=by_rule if q.gating is None else None)
            if q.unit:
                spec["unit"] = q.unit
            if q.tolerance:
                spec["tolerance"] = q.tolerance
            if q.why:
                spec["why"] = q.why
        if q.options:
            spec["options"] = q.options
        spec = {k: v for k, v in spec.items() if v is not None}
        items.append({"id": q.id, "text": q.text, **spec})
        if q.paraphrase:
            items.append({"id": q.id + "__para", "paraphrase_of": q.id, "text": q.paraphrase,
                          **spec})
    out = REPO_ROOT / "eval" / ("questions.yaml" if args.set == "v1" else "questions_hard.yaml")
    header = ("# Generated by scripts/build_questions.py from the reference pipeline's outputs. "
              "Do not edit by hand.\n"
              f"# config_sha256: {cfg['_sha256']}\n")
    out.write_text(header + yaml.safe_dump(items, sort_keys=False, allow_unicode=True, width=100),
                   encoding="utf-8")
    tags = pd.Series([i["gating"] for i in items]).value_counts().to_dict()
    print(f"{len(items)} items -> {out.relative_to(REPO_ROOT)}; gating tags: {json.dumps(tags)}")
    for i in items:
        if "paraphrase_of" not in i:
            print(f"  {i['id']:<32} {i['gating']:<14} {i.get('reference')}")


if __name__ == "__main__":
    main()
