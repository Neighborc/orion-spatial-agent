"""Gate stability: refit each gate (using the configured per-marker rules) on independent
subsamples and report the spread. Separate from run_reference.py because it doesn't change any
reference number.

    uv run python scripts/gate_stability.py [--reps 5]

Writes eval/results/reference/gate_stability.csv and gate_stability_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import anndata as ad

from orion_agent.config import REPO_ROOT, load_config, repo_path
from orion_agent.pipeline import gating_qc, io, phenotype, qc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "pipeline.yaml"))
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--results", default=str(REPO_ROOT / "eval" / "results" / "reference"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    g = cfg["gating"]
    t0 = time.perf_counter()
    adata = ad.concat([io.load_slide(s, repo_path(cfg["data_dir"]), cfg["pixel_size_um"])
                       for s in cfg["slides"]], merge="same", uns_merge="same")
    adata, _ = qc.apply_qc(adata, cfg["qc"])
    stab = gating_qc.gate_stability(adata, phenotype.marker_methods(g), g["gmm_components"],
                                    g["fit_subsample"], args.reps, cfg["seed"],
                                    g.get("target_fdr", 0.05))
    res = Path(args.results)
    res.mkdir(parents=True, exist_ok=True)
    stab.to_csv(res / "gate_stability.csv", index=False, float_format="%.5f")
    (res / "gate_stability_manifest.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "config_sha256": cfg["_sha256"],
        "reps": args.reps, "subsample_seeds": [cfg["seed"] + r for r in range(1, args.reps + 1)],
        "fit_subsample": g["fit_subsample"], "runtime_s": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(stab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
