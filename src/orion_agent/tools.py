"""Analysis tools the agent can call. Pure functions over the reference pipeline's outputs.

The MCP server (`mcp_server.py`) exposes each public function of `Tools` as one MCP tool. Every
function returns a small JSON-able dict, never a figure or a large table, so the whole tool output
fits in the agent's context and every number it can quote is in the tool-call log (the grounding
check in `evaluation.py` relies on that).

Data come from `ReferenceData`:
- per-cell table `outputs/reference/cells.parquet` (slide, x/y in µm, phenotype, distance to the
  nearest epithelial cell, niche), written by scripts/run_reference.py;
- summary tables in `eval/results/reference/` (enrichment, niches, gates, gating sensitivity).
Nothing here re-runs gating or permutations, so every call returns in about a second.

Numbers are rounded for the reader: fractions to 4 decimals, distances to 0.1 µm, log2 ratios to
2 decimals. The rounding is part of the tool contract and is what the agent should quote.
"""

from __future__ import annotations

import ast
import math
import operator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from orion_agent.config import REPO_ROOT, load_config

RESULTS_DIR = REPO_ROOT / "eval" / "results" / "reference"
CELLS_PATH = REPO_ROOT / "outputs" / "reference" / "cells.parquet"
USED_RULE = "per_marker (used)"

# Parent-level labels: cells that passed a parent gate but no child gate. Not cell types.
REMAINDER_LABELS = {"Immune": "CD45+ cells that are not T, B or macrophage by gating",
                    "T cell": "CD3e+ cells that are neither CD4+ nor CD8a+ by gating",
                    "Unknown": "cells that pass no lineage gate"}

LIMITATIONS = [
    "No regulatory T cell (Treg) class: FOXP3 gating is unreliable on these slides (only 58-78% "
    "of FOXP3+ cells are CD3e+), so FOXP3+ cells are not split out of CD4 T cells.",
    "'Epithelial' includes normal mucosa as well as tumor: the marker panel cannot separate them.",
    "Only cell tables are loaded (no H&E or immunofluorescence images, no clinical or outcome "
    "data, no other patients' slides).",
    "Cell types come from automatic per-slide gating. Immune-subtype counts change by factors of "
    "0.43-1.65 across reasonable gating rules; use gating_sensitivity to check a result.",
    "n = 3 slides from 3 patients: describe differences between slides, do not generalize to "
    "patients or to colorectal cancer.",
]


class ToolError(ValueError):
    """A bad argument. The message is returned to the agent so it can correct the call."""


def _r(x: float, nd: int) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


@dataclass
class ReferenceData:
    cells: pd.DataFrame            # imageid, x_um, y_um, phenotype, dist_to_epithelial_um, niche
    enrichment: pd.DataFrame
    niche_fractions: pd.DataFrame  # index niche, columns slides
    niche_centroids: pd.DataFrame  # index niche, columns phenotypes
    fraction_positive: pd.DataFrame
    gates: pd.DataFrame            # index marker, columns slides
    sensitivity_composition: pd.DataFrame
    sensitivity_infiltration: pd.DataFrame | None
    config: dict = field(default_factory=dict)

    @classmethod
    def load(cls, results_dir: Path = RESULTS_DIR, cells_path: Path = CELLS_PATH) -> ReferenceData:
        if not Path(cells_path).exists():
            raise FileNotFoundError(f"{cells_path} not found: run scripts/run_reference.py first")
        cells = pd.read_parquet(cells_path)
        cells["imageid"] = cells["imageid"].astype(str)
        cells["phenotype"] = cells["phenotype"].astype("category")
        rd = Path(results_dir)
        sens_inf = rd / "gating_sensitivity_infiltration.csv"
        return cls(
            cells=cells,
            enrichment=pd.read_csv(rd / "enrichment.csv"),
            niche_fractions=pd.read_csv(rd / "niche_fractions.csv", index_col=0),
            niche_centroids=pd.read_csv(rd / "niche_centroids.csv", index_col=0),
            fraction_positive=pd.read_csv(rd / "gating_fraction_positive.csv"),
            gates=pd.read_csv(rd / "gates.csv", index_col=0),
            sensitivity_composition=pd.read_csv(rd / "gating_sensitivity_composition.csv"),
            sensitivity_infiltration=pd.read_csv(sens_inf) if sens_inf.exists() else None,
            config=load_config(),
        )


class Tools:
    def __init__(self, data: ReferenceData):
        self.d = data
        self.slides = sorted(data.cells["imageid"].unique())
        self.phenotypes = sorted(map(str, data.cells["phenotype"].cat.categories))
        sp = data.config.get("spatial", {})
        self.interaction_radius_um = sp.get("interaction_radius_um", 20)

    # ---- argument checks ---------------------------------------------------------------------
    def _slide(self, slide: str) -> str:
        s = str(slide).strip().upper()
        if s not in self.slides:
            raise ToolError(f"unknown slide {slide!r}; loaded slides: {self.slides}")
        return s

    def _slides(self, slide: str) -> list[str]:
        return self.slides if str(slide).strip().lower() == "all" else [self._slide(slide)]

    def _type(self, cell_type: str) -> str:
        for p in self.phenotypes:
            if p.lower() == str(cell_type).strip().lower():
                return p
        raise ToolError(f"unknown cell type {cell_type!r}; available: {self.phenotypes}")

    # ---- tools -------------------------------------------------------------------------------
    def dataset_info(self) -> dict:
        """What is loaded: slides, cell counts, cell types, markers, parameters, limitations."""
        c = self.d.cells
        ext = c.groupby("imageid")[["x_um", "y_um"]].agg(["min", "max"])
        cfg = self.d.config
        return {
            "dataset": "Orion-CRC (Lin et al., Nature Cancer 2023): colorectal cancer resections, "
                       "19-plex immunofluorescence, single-cell tables",
            "slides": {s: {"n_cells": int((c["imageid"] == s).sum()),
                           "x_range_um": [_r(ext.loc[s, ("x_um", "min")], 0),
                                          _r(ext.loc[s, ("x_um", "max")], 0)],
                           "y_range_um": [_r(ext.loc[s, ("y_um", "min")], 0),
                                          _r(ext.loc[s, ("y_um", "max")], 0)]}
                       for s in self.slides},
            "cell_types": [p for p in self.phenotypes if p not in REMAINDER_LABELS],
            "remainder_labels": REMAINDER_LABELS,
            "gated_markers": list(self.d.gates.index),
            "parameters": {
                "pixel_size_um": cfg.get("pixel_size_um"),
                "neighborhood_enrichment_radius_um": self.interaction_radius_um,
                "enrichment_permutations": cfg.get("spatial", {}).get("interaction_permutations"),
                "niche_radius_um": cfg.get("spatial", {}).get("niche_radius_um"),
                "n_niches": len(self.d.niche_fractions),
                "gating_rule_used": "per-marker GMM rule (2-component posterior for CD45, Pan-CK, "
                                    "E-cadherin; midpoint of the top two of 3 components "
                                    "otherwise)",
                "alternative_gating_rules": sorted(
                    set(self.d.sensitivity_composition["alt_rule"])),
            },
            "limitations": LIMITATIONS,
        }

    def cell_type_composition(self, slide: str, x_min_um: float | None = None,
                              x_max_um: float | None = None, y_min_um: float | None = None,
                              y_max_um: float | None = None) -> dict:
        """Counts and fractions of every phenotype on one slide (or 'all'), optionally inside a
        rectangle in µm."""
        c = self.d.cells[self.d.cells["imageid"].isin(self._slides(slide))]
        box = (x_min_um, x_max_um, y_min_um, y_max_um)
        if any(v is not None for v in box):
            if any(v is None for v in box):
                raise ToolError("a region needs all four of x_min_um, x_max_um, y_min_um, "
                                "y_max_um")
            if x_min_um >= x_max_um or y_min_um >= y_max_um:
                raise ToolError("region bounds must satisfy min < max")
            c = c[c["x_um"].between(x_min_um, x_max_um) & c["y_um"].between(y_min_um, y_max_um)]
        n = len(c)
        counts = c["phenotype"].value_counts().reindex(self.phenotypes, fill_value=0)
        return {
            "slide": str(slide).upper() if str(slide).lower() != "all" else "all",
            "region_um": None if box[0] is None else
            {"x": [x_min_um, x_max_um], "y": [y_min_um, y_max_um]},
            "n_cells": int(n),
            "cell_types": {p: {"n": int(k), "fraction": _r(k / n, 4) if n else None}
                           for p, k in counts.items()},
        }

    def distance_to_epithelium(self, slide: str, cell_type: str, within_um: float = 20.0) -> dict:
        """Distance (µm) from each cell of `cell_type` to the nearest epithelial cell: n, median,
        quartiles, and the fraction within `within_um`."""
        s, t = self._slide(slide), self._type(cell_type)
        if t == "Epithelial":
            raise ToolError("for epithelial cells this is the distance to the nearest *other* "
                            "epithelial cell; choose a non-epithelial cell type")
        if not 0 < within_um <= 1000:
            raise ToolError("within_um must be in (0, 1000]")
        c = self.d.cells
        d = c.loc[(c["imageid"] == s) & (c["phenotype"] == t), "dist_to_epithelial_um"].dropna()
        if d.empty:
            return {"slide": s, "cell_type": t, "n": 0}
        return {"slide": s, "cell_type": t, "n": len(d),
                "median_um": _r(d.median(), 1), "q25_um": _r(d.quantile(0.25), 1),
                "q75_um": _r(d.quantile(0.75), 1), "within_um": within_um,
                "fraction_within": _r((d <= within_um).mean(), 4)}

    def neighborhood_enrichment(self, slide: str, cell_type: str, neighbor_type: str) -> dict:
        """How often `neighbor_type` cells lie within the enrichment radius of `cell_type` cells,
        against a label-permutation null (precomputed)."""
        s, a, b = self._slide(slide), self._type(cell_type), self._type(neighbor_type)
        e = self.d.enrichment
        row = e[(e["imageid"] == s) & (e["phenotype"] == a) & (e["neighbor_phenotype"] == b)]
        if row.empty:
            raise ToolError(f"no enrichment result for {a} -> {b} on {s}")
        r = row.iloc[0]
        n_perm = self.d.config.get("spatial", {}).get("interaction_permutations", 200)
        return {"slide": s, "cell_type": a, "neighbor_type": b,
                "radius_um": self.interaction_radius_um,
                "observed_pairs": int(r["observed"]), "expected_pairs": _r(r["perm_mean"], 1),
                "log2_ratio": _r(r["log2_ratio"], 2), "zscore": _r(r["zscore"], 1),
                "pvalue": _r(r["pvalue"], 4), "pvalue_floor": _r(1 / (n_perm + 1), 4),
                "direction": "enriched" if r["log2_ratio"] > 0 else "depleted",
                "note": "log2_ratio > 0 means more neighbor pairs than expected if labels were "
                        "random. With ~1-2M cells nearly every pair reaches the p-value floor; "
                        "judge effect size by log2_ratio."}

    def enrichment_ranking(self, slide: str, cell_type: str) -> dict:
        """All neighbor types of `cell_type` on one slide, ranked by log2 enrichment ratio."""
        s, a = self._slide(slide), self._type(cell_type)
        e = self.d.enrichment
        rows = e[(e["imageid"] == s) & (e["phenotype"] == a)].sort_values(
            "log2_ratio", ascending=False)
        return {"slide": s, "cell_type": a, "radius_um": self.interaction_radius_um,
                "neighbors_by_log2_ratio": [{"neighbor_type": r.neighbor_phenotype,
                                             "log2_ratio": _r(r.log2_ratio, 2)}
                                            for r in rows.itertuples()]}

    def cellular_niches(self, slide: str) -> dict:
        """Fraction of the slide's cells in each niche, and each niche's mean neighborhood
        composition (top cell types)."""
        s = self._slide(slide)
        frac = self.d.niche_fractions[s]
        out = []
        for niche, row in self.d.niche_centroids.iterrows():
            top = row.sort_values(ascending=False).head(3)
            out.append({"niche": int(niche), "fraction_of_cells": _r(frac.loc[niche], 4),
                        "top_neighborhood_types": {k: _r(v, 3) for k, v in top.items()}})
        return {"slide": s, "niche_radius_um": self.d.config.get("spatial", {}).get(
            "niche_radius_um"), "method": "k-means on per-cell neighborhood composition, "
            "fitted on all slides together", "niches": out}

    def marker_positivity(self, slide: str, marker: str) -> dict:
        """Fraction of cells above the gate for one marker, under each gating rule."""
        s = self._slide(slide)
        fp = self.d.fraction_positive
        markers = sorted(fp["marker"].unique())
        m = next((x for x in markers if x.lower() == str(marker).strip().lower()), None)
        if m is None:
            raise ToolError(f"unknown marker {marker!r}; gated markers: {markers}")
        rows = fp[(fp["imageid"] == s) & (fp["marker"] == m)]
        return {"slide": s, "marker": m,
                "gate_log1p_intensity": _r(self.d.gates.loc[m, s], 3),
                "fraction_positive_by_rule": {r.rule: _r(r.frac_positive, 4)
                                              for r in rows.itertuples()},
                "rule_used": USED_RULE}

    def gating_sensitivity(self, slide: str, cell_type: str) -> dict:
        """How much a cell type's fraction (and, if computed, its distance to epithelium) changes
        when the whole slide is re-gated with an alternative rule."""
        s, t = self._slide(slide), self._type(cell_type)
        sc = self.d.sensitivity_composition
        rows = sc[(sc["imageid"] == s) & (sc["phenotype"] == t)]
        if rows.empty:
            raise ToolError(f"no sensitivity result for {t} on {s}")
        out = {"slide": s, "cell_type": t, "fraction_used_rule": _r(rows["fraction"].iloc[0], 4),
               "fraction_by_alt_rule": {r.alt_rule: _r(r.fraction_alt, 4)
                                        for r in rows.itertuples()},
               "fold_change_by_alt_rule": {r.alt_rule: _r(r.fraction_alt / r.fraction, 2)
                                           if r.fraction else None for r in rows.itertuples()}}
        si = self.d.sensitivity_infiltration
        if si is not None and t != "Epithelial":
            near = [c for c in si.columns if c.startswith("frac_within_")][0]
            r = si[(si["imageid"] == s) & (si["phenotype"] == t)]
            out["distance_to_epithelium_by_rule"] = {
                x.rule: {"median_um": _r(x.median_dist_um, 1),
                         near.replace("frac_", "fraction_"): _r(getattr(x, near), 4)}
                for x in r.itertuples()}
        return out

    def calculate(self, expression: str) -> dict:
        """Evaluate arithmetic (+ - * / ** parentheses, abs, round, min, max, log2, log10, sqrt)
        so that derived numbers (ratios, differences) are computed, not estimated."""
        try:
            value = _safe_eval(expression)
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError) as e:
            raise ToolError(f"cannot evaluate {expression!r}: {e}") from None
        return {"expression": expression, "value": _r(value, 6)}


_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow}
_FUN = {"abs": abs, "round": round, "min": min, "max": max, "log2": math.log2,
        "log10": math.log10, "sqrt": math.sqrt}


def _safe_eval(expr: str) -> float:
    if len(expr) > 300:
        raise ValueError("expression too long")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            left, right = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _BIN[type(n.op)](left, right)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUN
                and not n.keywords):
            return _FUN[n.func.id](*[ev(a) for a in n.args])
        raise ValueError(f"unsupported syntax: {ast.dump(n)[:60]}")

    return float(ev(ast.parse(expr, mode="eval")))
