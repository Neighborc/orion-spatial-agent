"""Spatial statistics under the alternative gating rules, to tag eval questions as gating-robust
or gating-sensitive (DESIGN.md "Decisions").

run_reference.py already re-runs phenotypes under each rule in `gating.sensitivity_rules`, but
keeps only the composition. This script re-runs them and also computes, per rule, the distance
to the nearest epithelial cell, the infiltration summary and the neighborhood enrichment,
with the same config, seed and functions as the reference run.

    uv run python scripts/gating_sensitivity_spatial.py

Writes (committable):
  eval/results/reference/gating_sensitivity_infiltration.csv
  eval/results/reference/gating_sensitivity_enrichment.csv
  eval/results/reference/gating_sensitivity_spatial_manifest.json
and the per-cell labels and distances under each rule (gitignored):
  outputs/reference/cells_alt_rules.parquet
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad
import pandas as pd

from orion_agent.config import REPO_ROOT, load_config, repo_path
from orion_agent.pipeline import io, phenotype, qc, spatial


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--results", default=str(REPO_ROOT / "eval" / "results" / "reference"))
    ap.add_argument("--outputs", default=str(REPO_ROOT / "outputs" / "reference"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    g, sp_cfg, seed = cfg["gating"], cfg["spatial"], cfg["seed"]
    res, outd = Path(args.results), Path(args.outputs)
    res.mkdir(parents=True, exist_ok=True)
    outd.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    log("load + qc")
    adata = ad.concat([io.load_slide(s, repo_path(cfg["data_dir"]), cfg["pixel_size_um"])
                       for s in cfg["slides"]], merge="same", uns_merge="same")
    adata, _ = qc.apply_qc(adata, cfg["qc"])
    workflow = pd.read_csv(repo_path(g["workflow"]))
    obs = adata.obs[["imageid", "x_um", "y_um"]].copy()

    rules = {"per_marker (used)": g}
    for rule in g.get("sensitivity_rules", []):
        rules[rule] = dict(g, method=rule, method_overrides={})

    infil, enr, cells = [], [], pd.DataFrame(index=obs.index)
    for name, rule_cfg in rules.items():
        log(f"phenotype: {name}")
        labels, _, _ = phenotype.run_phenotyping(adata, rule_cfg, workflow, seed,
                                                 keep_scaled=False)
        log(f"distance + infiltration: {name}")
        dist = spatial.distance_to_type(obs, labels)
        infil.append(spatial.infiltration_summary(obs, labels, dist, sp_cfg["near_epithelium_um"])
                     .assign(rule=name))
        log(f"enrichment: {name}")
        enr.append(spatial.neighborhood_enrichment(obs, labels, sp_cfg["interaction_radius_um"],
                                                   sp_cfg["interaction_permutations"], seed)
                   .assign(rule=name))
        cells[f"phenotype__{name}"] = pd.Categorical(labels.to_numpy())
        cells[f"dist_um__{name}"] = dist.to_numpy().astype("float32")

    pd.concat(infil).to_csv(res / "gating_sensitivity_infiltration.csv", index=False,
                            float_format="%.4f")
    pd.concat(enr).to_csv(res / "gating_sensitivity_enrichment.csv", index=False,
                          float_format="%.4f")
    cells.assign(imageid=obs["imageid"].astype(str).to_numpy()).to_parquet(
        outd / "cells_alt_rules.parquet")
    (res / "gating_sensitivity_spatial_manifest.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "config_sha256": cfg["_sha256"],
        "rules": list(rules), "slides": cfg["slides"], "seed": seed,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
