# DESIGN: orion-spatial-agent
*Created 2026-12-08. Status (2026-12-14): W1, W2 and W3 done: reference pipeline, comparison with Lin et al. 2023, agent, standard and hard question sets evaluated at k = 5 (README). Open: blog post; an evaluation with a weaker model or lower effort to show the harness detects errors.*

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
5. **Biological sanity:** reproduce 2–3 qualitative findings from Lin et al. 2023 (e.g. immune composition differences at the tumor boundary). Cite figure numbers; don't over-claim. *Done 2026-12-14, narrowed:* the paper's spatial findings are survival models over 40 specimens (Immunoscore-style IFMs, LDA topics), which 3 slides can't reproduce; the comparison is per-marker positive fractions against its Fig. 2c / Extended Data Fig. 3b (README, `lin2023_comparison.csv`). Finding: broad markers agree; dim immune markers are at the paper's low end under our gates and mid-range under its own GMM/FDR rule.
6. **Intervention A/B (stretch):** e.g. a "verify-before-answer" tool or a pre-registered analysis plan. Does it reduce wrong or unsupported answers? Report it with the variance caveat.

## Milestones (2–3 weekends)
- **W1:** download 3 slides; reference pipeline (qc → phenotype → spatial) with unit tests on synthetic data; sanity plots vs the paper.
- **W2:** MCP server + agent loop with tool-call logging; 20 questions with reference answers.
- **W3:** eval harness (k = 5), results table, README as an evaluation report, blog post.
- **Stretch:** H&E → IF virtual staining (pixel / cell / tissue-level evaluation) as an extra agent tool. Needs the images.

## Decisions
- **Spatial library: scimap** (decided 2026-12-09). It is used for rescaling and hierarchical phenotyping (`pp.rescale`, `tl.phenotype_cells`), and as an independent cross-check of neighbor counts and distances in the tests. Neighborhood enrichment, distances and niches are implemented in `pipeline/spatial.py` on a sparse radius graph, because scimap 2.4's `tl.spatial_interaction` draws its permutations unseeded inside joblib workers (p-values change from run to run) and does not scale to ~2M cells per slide.
- **Gating: per-slide GMM on log1p intensity, with the rule chosen per marker** (decided 2026-12-09):
  - CD45, Pan-CK and E-cadherin (abundant lineage markers) use `gmm2_posterior` (2 components, gate where P(high | x) = 0.5).
  - All other markers use scimap's rule, `gmm_midpoint_top2` (midpoint of the two highest of 3 component means).

  Evidence:
  - *Synthetic:* the midpoint rule puts the gate inside the positive mode when positives are common. At 50% positives it calls under 40% positive (`tests/test_phenotype.py`).
  - *Real data:* there is no ground truth, so the rules are judged by lineage consistency (`pipeline/gating_qc.py`; numbers below from `eval/results/reference/gating_lineage_consistency.csv`, CRC01–03). The 2-component rules (posterior; and `gmm2_fdr`, the FDR rule from Lin et al.'s `CycIF_findcutoff.m`) over-call dim, rare markers, because their "high" component is the background's tail: 55–82% of CD8a+ cells were also CD4+, and 38–66% of CD20+ cells were CD3e+. The midpoint rule splits Pan-CK: only 64–72% of Pan-CK+ cells were E-cadherin+ (vs 88–96%). The per-marker choice has the best composite consistency score on every slide (0.82 / 0.76 / 0.72, vs at most 0.79 / 0.73 / 0.66 for any single rule; `gating_consistency_score.csv`). Its one weaker check is Pan-CK → CD45 co-positivity (11–18% vs 2%).
  - *Residual:* co-positivity remains under any rule (e.g. CD3e+ in only 52% of CD8a+ cells in CRC03). This is consistent with spillover between touching cells and segmentation error, and is reported, not tuned away.

  Every alternative rule is re-run in full as a sensitivity analysis. Gates are computed by us and passed to scimap explicitly, because scimap 2.4's `method='by_image'` maps fitted gates back by marker name only. Refitting each gate on 5 independent subsamples moves positive fractions by at most 1.7 percentage points (`gate_stability.csv`), so the rule matters far more than sampling noise.

  *Implication for the agent eval:*
  - Per-cell labels agree on 67–74% of cells between the per-marker gates and scimap's default rule, and on 86–90% with the all-2-component rule (`gating_sensitivity_agreement.csv`).
  - Across rules, named immune types change by factors of 0.43–1.65 (e.g. macrophages 0.43× in CRC01 under scimap's rule; CD4 T 1.62× under the all-2-component rule). The parent-level remainder groups ('T cell', 'Immune') change by up to about 4.5× (`gating_sensitivity_composition.csv`).
  - Therefore every W2 question is tagged **gating-robust** (its reference answer, e.g. a ranking or direction of effect, is the same under all three rules) or **gating-sensitive** (it is not). Results are reported for both groups.
- **Phenotypes** (`configs/phenotype_workflow.csv`): Immune (CD45) → T (CD3e) → CD4 T / CD8 T; B (CD20); Macrophage (CD68 or CD163); Epithelial (Pan-CK or E-cadherin); Endothelial (CD31); SMA+ stroma. Cells that pass a parent gate but no child gate keep the parent label ('Immune', 'T cell').
  - **No Treg class** (decided 2026-12-09). FOXP3 calls are not reliable on these slides under any gating rule tried: only 58–78% of FOXP3+ cells are CD3e+ (`gating_lineage_consistency.csv`), and a Treg level would label 34–42% of the CD4 lineage as Treg, which is implausibly high. FOXP3 is still gated and its lineage checks are reported, but FOXP3+ cells are not split out of CD4 T cells. Candidate causes: low FOXP3 signal-to-noise, and spillover between touching cells in dense lymphoid regions. "Epithelial" is not called "tumor": these resections also contain normal mucosa, and the panel has no marker that separates the two.
- **Pixel size 0.325 µm**, read from the OME-XML of the CRC01 mask. All spatial parameters are in µm.
- **Agent runtime: headless Claude Code (`claude -p`) on a Claude Max plan, with the Anthropic SDK loop kept as an alternative** (decided 2026-12-14; `runtime` in `configs/agent.yaml`). Both runtimes use `claude-opus-5-5` at effort `medium`, the same system prompt and the same MCP server, and produce the same run log (every model turn with the model that served it and its usage, every tool call with input and full output), so scoring and grounding are identical.
  - *Claude Code (default):* runs on the subscription instead of API credits. The session is isolated so the agent sees only the analysis tools: `--tools ""` (no shell, file reading or web), `--strict-mcp-config` with only this server, `--setting-sources ""` (no CLAUDE.md, hooks or permission rules), skills off, our `--system-prompt`, an empty temporary working directory, and API keys removed from the environment. Limitation: Claude Code still adds its own harness context (environment details, safety rules, account context), so the agent is not seeing only our prompt; and token counts are reported as an API list-price equivalent, not a bill.
  - *SDK (`runtime: sdk`):* a hand-written tool loop over the MCP server, billed to API credits, with server-side refusal fallback. Exact control of the request; used for the unit tests.
- **Tools serve precomputed results, not live re-analysis** (`src/orion_agent/tools.py`). They read the reference run's per-cell table and summary CSVs, so each call takes about a second and returns a small JSON. Parameters that are cheap to vary are exposed (a rectangle for composition, the distance threshold); expensive ones are fixed and stated (enrichment radius 20 µm with 200 permutations, 8 niches). A `calculate` tool does arithmetic, so every number in an answer can be traced to a tool output.
- **Reference answers are computed independently of the tools** (`scripts/build_questions.py`, plain pandas over the pipeline outputs), so a tool bug shows up as a disagreement instead of being copied into the answer key. The script also checks that the sensitivity re-run reproduces the reference run exactly.
- **Grounding check** (`src/orion_agent/evaluation.py`): a number written with d decimals in the final reply is supported if a value from the run's tool outputs or inputs, or the question, rounds to it at d decimals (also allowing fraction <-> percent). Integers 0-10 count as supported (mostly counts of things in the text). It is a lower bound on unsupported claims: a number can be traceable and still misused.
- **Uncertainty is reported over questions, not runs.** Runs of one question are correlated, so accuracy intervals bootstrap over questions; per-question spread across the k = 5 runs is reported separately.

## Non-goals
Training foundation models; using the 105 GB IF images in v1; clinical claims.
