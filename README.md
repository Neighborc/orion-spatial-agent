# orion-spatial-agent

**Can an LLM agent be trusted to run a spatial tissue analysis?** This project gives an agent a spatial single-cell analysis pipeline for multiplex tissue imaging, exposed as MCP tools, and then measures its answers: correctness against a deterministic reference pipeline, run-to-run variance, and how often it states numbers no tool produced.

Data: [Orion-CRC](https://zenodo.org/records/7637988) (Lin et al., *Nature Cancer* 2023): same-section H&E + 19-plex immunofluorescence in colorectal cancer.

> 🚧 Work in progress. W1 (reference pipeline), W2 (agent) and W3 (evaluation, first run) are done; the comparison with Lin et al. 2023 is still open. See [DESIGN.md](DESIGN.md).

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
  - Consequence for the agent evaluation: each question is tagged gating-robust or gating-sensitive, and results are reported for both.
- **Immune cells are under-represented next to epithelium on all three slides.** At a 20 µm radius, CD8 T cell–epithelial neighbor pairs occur at 2^−1.2 to 2^−3.1 of the permutation expectation. Lymphocytes cluster with each other: B–B pairs are 2^5.5 to 2^6.9 times expected, consistent with lymphoid aggregates ([`enrichment.csv`](eval/results/reference/enrichment.csv)). At about 1–2M cells per slide, 298 of 300 pair tests hit the permutation p-value floor (1/201), even for small effects, so the figure shows effect sizes.
- **Slides differ in how close CD8 T cells sit to the epithelium.** Median distance is 27 µm in CRC01 vs 57 µm and 78 µm in CRC02/03, and 42% vs 32% and 19% are within 20 µm ([`infiltration.csv`](eval/results/reference/infiltration.csv)).

![Neighborhood enrichment](eval/results/reference/figures/enrichment.png)

Known limitations:
- "Epithelial" includes normal mucosa as well as tumor; the panel can't separate them.
- Co-positivity remains under any gate (e.g. only 52% of CD8a+ cells are CD3e+ in CRC03). This is consistent with signal spillover between touching cells.
- The comparison with Lin et al. 2023 has not been done yet.

## Agent evaluation (W2/W3)

The agent is Claude Opus 5.5 (`claude-opus-5-5`, effort `medium`), run through headless Claude Code with only nine MCP analysis tools ([`tools.py`](src/orion_agent/tools.py)): no shell, no file access, no web. It answers each question in prose and ends with a JSON answer. Settings are in [`configs/agent.yaml`](configs/agent.yaml); the system prompt is [`configs/agent_system_prompt.md`](configs/agent_system_prompt.md).

**Question set** ([`eval/questions.yaml`](eval/questions.yaml), built by [`scripts/build_questions.py`](scripts/build_questions.py)): 24 questions plus 6 paraphrases, 30 items in all.
- 19 answerable questions cover composition, infiltration, enrichment, niches, marker positivity and gating. Their reference answers are computed from the pipeline's outputs directly, not through the agent's tools.
- 5 questions should be declined because the data can't answer them (Treg fraction, tumor vs normal, survival, a slide that isn't loaded, H&E morphology).
- Each answerable question is tagged by whether its answer survives the two alternative gating rules ([`scripts/gating_sensitivity_spatial.py`](scripts/gating_sensitivity_spatial.py)): 7 gating-robust, 10 gating-sensitive, 2 not assessed (originals only).

**Scoring** ([`evaluation.py`](src/orion_agent/evaluation.py)): numbers within a stated tolerance, choices, rankings and sets exactly. Grounding: every number in the reply must match a tool output, tool input or the question at the precision written (×100 for percentages allowed; integers 0–10 and ordinals are skipped). Intervals are bootstrap 95% CIs over questions, because repeated runs of one question aren't independent.

![Per-question accuracy and grounding](eval/results/agent/v1/figures/per_question.png)

**Results** (run `v1`, k = 5 runs per item, 150 runs; [`summary.json`](eval/results/agent/v1/summary.json), per-run [`scores.csv`](eval/results/agent/v1/scores.csv)):
- **Every run was scored correct.** 120/120 answerable runs and 30/30 decline runs, with no wrong declines, no missing answers and no tool errors. Accuracy is 1.0 in every gating group (robust n = 7, sensitive n = 10). Answers were identical across the 5 repeats for 23 of 24 answerable items; the exception gave 0.008 in four runs and 0.007986 in one, both within tolerance.
- **The question set is too easy to separate anything.** A ceiling result says the agent can look up and report these values reliably. It does not show the gating-robust/sensitive split matters to the agent, and the bootstrap CIs collapse to [1.0, 1.0] when nothing fails. With 24 answerable items all correct, the data are still consistent with an item-level failure rate of up to about 12% (rule of three, 3/24). A harder set is the next step: multi-step questions, questions needing `calculate`, and ambiguous wording.
- **Grounding:** 4 of 1,253 numbers in replies (0.3%) didn't match a tool output, in 4 of 150 runs (2.7%; per-question 95% CI 0–6.7%). All four were mental arithmetic, correct to the precision given: "about 120 times more pairs than expected" (2^6.93 ≈ 122) in two runs, and "CD8 and CD4 T cells are only 0.05 apart" (1.458 − 1.407 = 0.051) in two runs. The system prompt asks for `calculate` in such cases; 12 runs used it.
- **Declines:** all 30 decline runs gave a reason from the dataset's documented limitations, after one tool call (`dataset_info`).
- **Gating caveats:** 31 runs called `gating_sensitivity` unprompted and reported the range under other rules.
- **Cost:** median 8.2 s and 2.7 tool calls per run. On a Claude Max plan the runs are not billed separately; at API list prices the same tokens would cost about $4.19 in all ($0.028 per run).

Limitations of this evaluation:
- One model at one effort level, and one question set written by the same person who built the tools.
- Claude Code adds its own harness context to the system prompt, so the agent doesn't see only ours (see [DESIGN.md](DESIGN.md)).
- The grounding check matches values, not meaning: a correct number quoted in the wrong context would pass.

## Quickstart
```bash
scripts/download_tables.sh CRC01 CRC02 CRC03   # ~2.4 GB, anonymous S3, needs the aws CLI
uv sync
uv run pytest                                  # synthetic-data unit tests, ~5 s
uv run python scripts/run_reference.py         # ~20 min, peak RAM ~15 GB (4.9M cells)
uv run python scripts/gate_stability.py        # gate refits on independent subsamples
uv run python scripts/gating_sensitivity_spatial.py  # ~25 min, distances/enrichment under alternative gates
uv run python scripts/build_questions.py       # eval/questions.yaml with reference answers
uv run python eval/run_eval.py --tag v1 --k 5  # 150 agent runs, ~11 min; needs a signed-in `claude` CLI
uv run python eval/plot_eval.py --tag v1
```
`runtime: sdk` in `configs/agent.yaml` runs the agent through the Anthropic SDK instead, billed to API credits (`ant auth login` or `ANTHROPIC_API_KEY`).

## License
Code: MIT. Data: see the Orion-CRC record for its licence and citation.
