"""Run the reference pipeline (QC -> gating -> phenotypes -> spatial) on the configured slides.

    uv run python scripts/run_reference.py [--config configs/pipeline.yaml] [--slides CRC01 ...]

Writes small, committable summaries + figures to eval/results/reference/ (with manifest.json),
and the per-cell table to outputs/reference/cells.parquet (gitignored).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import pandas as pd

from orion_agent.config import REPO_ROOT, load_config, repo_path
from orion_agent.pipeline import gating_qc, io, phenotype, qc, report, spatial


def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=False).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--slides", nargs="*")
    ap.add_argument("--results", default=str(REPO_ROOT / "eval" / "results" / "reference"))
    ap.add_argument("--outputs", default=str(REPO_ROOT / "outputs" / "reference"))
    ap.add_argument("--no-sensitivity", action="store_true",
                    help="skip the gating-rule sensitivity re-runs (~5 min each)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    slides = args.slides or cfg["slides"]
    seed = cfg["seed"]
    res, outd, figd = Path(args.results), Path(args.outputs), Path(args.results) / "figures"
    for d in (res, outd, figd):
        d.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    def step(name):
        t = time.perf_counter()
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
        return lambda: timings.__setitem__(name, round(time.perf_counter() - t, 1))

    # 1. load
    done = step("load")
    data_dir = repo_path(cfg["data_dir"])
    inputs = {}
    parts = []
    for s in slides:
        src = io.find_table(s, data_dir)
        inputs[s] = {"file": src.name, "bytes": src.stat().st_size, "sha256": sha256_file(src)}
        parts.append(io.load_slide(s, data_dir, cfg["pixel_size_um"]))
    adata = ad.concat(parts, merge="same", uns_merge="same")
    del parts
    done()

    # 2. QC
    done = step("qc")
    adata, qc_report = qc.apply_qc(adata, cfg["qc"])
    qc_report.to_csv(res / "qc_report.csv")
    done()

    # 3. gating + phenotypes
    done = step("phenotype")
    gcfg = cfg["gating"]
    workflow = pd.read_csv(repo_path(gcfg["workflow"]))
    labels, gates, _ = phenotype.run_phenotyping(adata, gcfg, workflow, seed, keep_scaled=False)
    gates.to_csv(res / "gates.csv", float_format="%.4f")
    pd.Series(phenotype.marker_methods(gcfg), name="rule").rename_axis("marker").to_csv(
        res / "gate_rules.csv")
    comp = phenotype.composition(labels, adata.obs["imageid"])
    comp.to_csv(res / "composition.csv", index=False, float_format="%.5f")
    done()

    # 3b. gate quality: lineage consistency of the gates used and of each single-rule alternative
    done = step("gating diagnostics")
    imageid = adata.obs["imageid"]
    rule_gates = {"per_marker (used)": gates}
    for rule in ("gmm_midpoint_top2", "gmm2_posterior", "gmm2_fdr"):
        rule_gates[rule] = phenotype.compute_gates(
            adata, gcfg["markers"], gcfg["gmm_components"], gcfg["fit_subsample"], seed,
            method=rule, target_fdr=gcfg.get("target_fdr", 0.05))
    lineage, frac_pos = [], []
    for name, g in rule_gates.items():
        pos = gating_qc.positivity(adata, g)
        lc = gating_qc.lineage_consistency(pos, imageid, gcfg["lineage_checks"])
        lineage.append(lc.assign(rule=name))
        fp = pos.groupby(imageid.astype(str).to_numpy()).mean()
        frac_pos.append(fp.stack().rename("frac_positive").rename_axis(["imageid", "marker"])
                        .reset_index().assign(rule=name))
    lineage = pd.concat(lineage)
    lineage.to_csv(res / "gating_lineage_consistency.csv", index=False, float_format="%.4f")
    pd.concat(frac_pos).to_csv(res / "gating_fraction_positive.csv", index=False,
                               float_format="%.5f")
    score = lineage.groupby("rule").apply(gating_qc.consistency_score, include_groups=False)
    score.to_csv(res / "gating_consistency_score.csv", float_format="%.4f")
    done()

    # 3c. gating sensitivity: full re-run of phenotypes with each alternative rule on all markers
    if not args.no_sensitivity:
        done = step("gating sensitivity")
        sens, agree = [], []
        for rule in gcfg.get("sensitivity_rules", []):
            alt_cfg = dict(gcfg, method=rule, method_overrides={})
            alt_labels, _, _ = phenotype.run_phenotyping(adata, alt_cfg, workflow, seed,
                                                         keep_scaled=False)
            alt_comp = phenotype.composition(alt_labels, imageid)
            sens.append(comp.merge(alt_comp, on=["imageid", "phenotype"], how="outer",
                                   suffixes=("", "_alt")).fillna(0).assign(alt_rule=rule))
            a = (labels == alt_labels).groupby(imageid.astype(str).to_numpy()).mean()
            agree.append(pd.DataFrame({"imageid": a.index, "label_agreement": a.values,
                                       "alt_rule": rule}))
            del alt_labels
        pd.concat(sens).to_csv(res / "gating_sensitivity_composition.csv", index=False,
                               float_format="%.5f")
        pd.concat(agree).to_csv(res / "gating_sensitivity_agreement.csv", index=False,
                                float_format="%.5f")
        done()

    # 4. spatial
    sp_cfg = cfg["spatial"]
    obs = adata.obs[["imageid", "x_um", "y_um"]].copy()
    done = step("distance to epithelium")
    dist = spatial.distance_to_type(obs, labels)
    infil = spatial.infiltration_summary(obs, labels, dist, sp_cfg["near_epithelium_um"])
    infil.to_csv(res / "infiltration.csv", index=False, float_format="%.4f")
    done()

    done = step("neighborhood enrichment")
    enr = spatial.neighborhood_enrichment(obs, labels, sp_cfg["interaction_radius_um"],
                                          sp_cfg["interaction_permutations"], seed)
    enr.to_csv(res / "enrichment.csv", index=False, float_format="%.4f")
    done()

    done = step("niches")
    types = sorted(labels.unique())
    compo = spatial.neighborhood_composition(obs, labels, sp_cfg["niche_radius_um"], types)
    niche, centroids = spatial.cellular_niches(compo, sp_cfg["niche_k"], seed)
    centroids.to_csv(res / "niche_centroids.csv", float_format="%.4f")
    niche_frac = pd.crosstab(niche, obs["imageid"].astype(str), normalize="columns")
    niche_frac.to_csv(res / "niche_fractions.csv", float_format="%.5f")
    done()

    # 5. per-cell table (gitignored)
    done = step("write per-cell table")
    cells = obs.assign(phenotype=labels.values, dist_to_epithelial_um=dist.values,
                       niche=niche.values)
    cells.to_parquet(outd / "cells.parquet")
    done()

    # 6. figures
    done = step("figures")
    report.composition_bars(comp, figd / "composition.png")
    report.enrichment_heatmaps(enr, figd / "enrichment.png", clip=2.0)
    report.distance_boxplots(obs, labels, dist, figd / "distance_to_epithelium.png",
                             sp_cfg["near_epithelium_um"])
    report.niche_heatmap(report.fold_columns(centroids), niche_frac, figd / "niches.png")
    for s in slides:
        report.gate_histograms(adata, gates, s, figd / f"gates_{s}.png",
                               rules=phenotype.marker_methods(gcfg),
                               alt_gates=rule_gates["gmm2_posterior"],
                               alt_label="2-component posterior rule")
        report.phenotype_maps(obs, labels, s, figd / f"phenotype_map_{s}.png", seed=seed)
    done()

    pkgs = ["scimap", "anndata", "numpy", "pandas", "scipy", "scikit-learn", "matplotlib"]
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit(),
        "config_path": str(Path(cfg["_path"]).relative_to(REPO_ROOT)).replace("\\", "/"),
        "config_sha256": cfg["_sha256"],
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "workflow_csv_sha256": sha256_file(repo_path(cfg["gating"]["workflow"])),
        "slides": slides,
        "inputs": inputs,
        "n_cells_after_qc": {s: int(n) for s, n in obs["imageid"].astype(str).value_counts()
                             .sort_index().items()},
        "packages": {p: version(p) for p in pkgs},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timings_s": timings,
    }
    (res / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
