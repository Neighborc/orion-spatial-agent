# orion-spatial-agent

**Can an LLM agent be trusted to run a spatial tissue analysis?** This project gives an agent a spatial single-cell analysis pipeline for multiplex tissue imaging, exposed as MCP tools, and then measures its answers: correctness against a deterministic reference pipeline, run-to-run variance, and how often it states numbers no tool produced.

Data: [Orion-CRC](https://zenodo.org/records/7637988) (Lin et al., *Nature Cancer* 2023): same-section H&E + 19-plex immunofluorescence in colorectal cancer.

> 🚧 Work in progress. Milestone W1 (the reference pipeline) is done. The agent (W2) and the evaluation harness (W3) are next. See [DESIGN.md](DESIGN.md) for the plan.

## Reference pipeline (W1)

The pipeline is deterministic and unit-tested: QC → per-slide gating → hierarchical phenotypes ([scimap](https://github.com/labsyspharm/scimap)) → spatial statistics (neighborhood enrichment against a label-permutation null, distance to epithelium, k-means cellular niches). Every choice that affects a number is in [`configs/pipeline.yaml`](configs/pipeline.yaml). Each run writes a manifest (config hash, git commit, input-file SHA-256, package versions) to [`eval/results/reference/manifest.json`](eval/results/reference/manifest.json).

Current scope: 3 slides (CRC01–03), 4.83M cells after QC (98.3% kept per slide; [`qc_report.csv`](eval/results/reference/qc_report.csv)).

![Cell-type composition per slide](eval/results/reference/figures/composition.png)

**What W1 found (n = 3 slides, so these are descriptions, not population estimates):**

- **Gating is the largest source of uncertainty, and the choice has to be justified.** The marker distributions are mostly not cleanly bimodal, and the automatic GMM rules disagree:
  - Per-cell labels from scimap's default rule agree with the gates used here on only 67–74% of cells, and on 86–90% for a 2-component posterior rule ([`gating_sensitivity_agreement.csv`](eval/results/reference/gating_sensitivity_agreement.csv)).
  - Rules were compared without ground truth, using lineage consistency. For example, FOXP3+ cells should be CD3e+, and CD20+ cells should be CD3e−.
  - The per-marker choice used here scores best on every slide ([`gating_consistency_score.csv`](eval/results/reference/gating_consistency_score.csv); reasoning in [DESIGN.md § Decisions](DESIGN.md#decisions)).
  - Refitting gates on 5 independent subsamples moves any marker's positive fraction by at most 1.7 percentage points ([`gate_stability.csv`](eval/results/reference/gate_stability.csv)), so the rule matters far more than sampling noise.
  - **FOXP3 is not usable for Tregs on these slides.** Only 58–78% of FOXP3+ cells are CD3e+, and a Treg class would label 34–42% of the CD4 lineage as Treg. Tregs are therefore not split out of CD4 T cells.
  - Consequence for the agent evaluation: each question will be tagged gating-robust or gating-sensitive, and results reported for both.
- **Immune cells are under-represented next to epithelium on all three slides.** At a 20 µm radius, CD8 T cell–epithelial neighbor pairs occur at 2^−1.2 to 2^−3.1 of the permutation expectation. Lymphocytes cluster with each other: B–B pairs are 2^5.5 to 2^6.9 times expected, consistent with lymphoid aggregates ([`enrichment.csv`](eval/results/reference/enrichment.csv)). At about 1–2M cells per slide, 298 of 300 pair tests hit the permutation p-value floor (1/201), even for small effects, so the figure shows effect sizes.
- **Slides differ in how close CD8 T cells sit to the epithelium.** Median distance is 27 µm in CRC01 vs 57 µm and 78 µm in CRC02/03, and 42% vs 32% and 19% are within 20 µm ([`infiltration.csv`](eval/results/reference/infiltration.csv)).

![Neighborhood enrichment](eval/results/reference/figures/enrichment.png)

Known limitations:
- "Epithelial" includes normal mucosa as well as tumor; the panel can't separate them.
- Co-positivity remains under any gate (e.g. only 52% of CD8a+ cells are CD3e+ in CRC03). This is consistent with signal spillover between touching cells.
- The comparison with Lin et al. 2023 has not been done yet.

## Quickstart
```bash
scripts/download_tables.sh CRC01 CRC02 CRC03   # ~2.4 GB, anonymous S3, needs the aws CLI
uv sync
uv run pytest                                  # synthetic-data unit tests, ~5 s
uv run python scripts/run_reference.py         # ~20 min, peak RAM ~15 GB (4.9M cells)
uv run python scripts/gate_stability.py        # gate refits on independent subsamples
```

## License
Code: MIT. Data: see the Orion-CRC record for its licence and citation.
