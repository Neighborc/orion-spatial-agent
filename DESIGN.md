# DESIGN: orion-spatial-agent
*Created 2026-12-08. Status: scaffold only; no code yet.*

## One line
An MCP server that exposes a spatial single-cell analysis pipeline for multiplex tissue imaging, an LLM agent that answers biological questions with it, and an **evaluation harness that measures whether the agent's answers can be trusted**: correctness against a reference pipeline, run-to-run variance, and unsupported-claim rate.

## Why
- LLM agents are starting to run scientific analyses (coding agents, MCP servers for PhysiCell/MaBoSS, LLM-synthesized model rules). The open question is reliability: an agent that confidently reports a wrong immune-infiltration statistic is worse than no agent.
- Prior result this builds on (automationbench-harness): for tool-using agents, per-task variance across repeated runs was as large as intervention effects, so single-run evaluations mislead. This project applies that lesson to a real scientific workflow.
- Target audience: computational-pathology / spatial-biology groups, specifically OHSU's QBI Lab (Chang), whose miniMTI work uses this dataset.

## Data: Orion-CRC (Lin et al., *Nature Cancer* 2023)
- Same-section H&E + 19-channel multiplex immunofluorescence on colorectal cancer, 40 slides (CRC01–CRC40).
- Public, anonymous S3, verified 2026-12-08: `s3://lin-2023-orion-crc/data/CRCnn/` (us-east-1, `--no-sign-request`). Licence MIT per Zenodo record 7637988 (re-check and cite).
- Per slide:

  | File | Size |
  |---|---|
  | `*-CRCnn.csv` single-cell table | ~0.8 GB (41 tables, 32.8 GB total) |
  | `*-mask.ome.tif` cell segmentation | ~0.26 GB |
  | H&E `*registered.ome.tif` | ~1 GB |
  | IF `*.ome.tiff` | ~105 GB, **not needed for v1** |
  | `markers.csv` | tiny |

- **Table columns:**
  - `CellID`
  - 19 marker mean intensities: Hoechst, AF1 (autofluorescence), CD31, CD45, CD68, Argo550, CD4, FOXP3, CD8a, CD45RO, CD20, PD-L1, CD3e, CD163, E-cadherin, PD-1, Ki67, Pan-CK, SMA
  - position: `X_centroid`, `Y_centroid`
  - morphology: Area, Major/MinorAxisLength, Eccentricity, Solidity, Extent, Orientation
- **CRC33 is split into two sections** (`CRC33_01`, `CRC33_02`): 41 tables for 40 patients. Treat them as one patient in any split.
- **No cell-type labels.** Phenotyping by gating is part of the pipeline, and the gating thresholds are themselves an evaluated choice.
- **v1 scope:** 3–4 slides of tables (~3 GB). The images are only needed for the stretch goal.

## Architecture
```
data/ (gitignored)            scripts/download_tables.sh
src/orion_agent/
  pipeline/                   deterministic reference implementation (pure functions, no LLM)
    io.py                     load table, subsample, ROI crop
    qc.py                     drop artifacts (Hoechst/area filters), log-transform, per-slide normalization
    phenotype.py              hierarchical gating → cell types (tumor, T cell (CD4/CD8/Treg), B, macrophage (CD68/CD163), endothelial, stroma)
    spatial.py                neighborhood enrichment, distance-to-tumor-boundary, cellular niches (k-NN composition + clustering)
    report.py                 tables + figures
  mcp_server.py               exposes pipeline steps as MCP tools (typed inputs, returns small JSON + artifact paths)
  agent.py                    runs a question through Claude with the MCP tools; logs every tool call
eval/
  questions.yaml              ~20 questions with reference answers computed by the reference pipeline (+ tolerance)
  run_eval.py                 k repeats per question → correctness, variance, tool-call audit, unsupported-claim rate
  results/                    committed summaries only
tests/                        unit tests for the pipeline (synthetic tables, known answers)
```

## Evaluation (the point of the project)
1. **Correctness:** the agent's numeric answers vs the reference pipeline, within a tolerance. Categorical answers are exact match.
2. **Variance:** k = 5 runs per question. Report per-question agreement and the spread of numeric answers. Lead with this.
3. **Grounding:** every number in the agent's final answer must appear in a tool output. Automated check: parse numbers and match them to the tool-call log. Report the unsupported-claim rate.
4. **Robustness:** perturbed prompts (paraphrases), and questions that *can't* be answered from the data, where the right behavior is to decline.
5. **Biological sanity:** reproduce 2–3 qualitative findings from Lin et al. 2023 (e.g. immune composition differences at the tumor boundary). Cite figure numbers; don't over-claim.
6. **Intervention A/B (stretch):** e.g. a "verify-before-answer" tool or a pre-registered analysis plan. Does it reduce wrong or unsupported answers? Report it with the variance caveat.

## Milestones (2–3 weekends)
- **W1:** download 3 slides; reference pipeline (qc → phenotype → spatial) with unit tests on synthetic data; sanity plots vs the paper.
- **W2:** MCP server + agent loop with tool-call logging; 20 questions with reference answers.
- **W3:** eval harness (k = 5), results table, README as an evaluation report, blog post.
- **Stretch:** H&E → IF virtual staining (pixel / cell / tissue-level evaluation) as an extra agent tool. Needs the images.

## Decisions to make early
- Spatial library: **squidpy** (AnnData ecosystem) vs **scimap** (built for CyCIF/Orion-style data by the same community). Pick one; don't wrap both.
- Gating: manual thresholds per marker (Gaussian-mixture on log intensity) vs a published gating table. Record the choice; it drives every downstream number.
- Agent runtime: Claude via the Anthropic SDK with an MCP client, vs Claude Code headless. Use current model IDs (check the claude-api skill).

## Non-goals
Training foundation models; using the 105 GB IF images in v1; clinical claims.
