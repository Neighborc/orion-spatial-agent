# orion-spatial-agent

**Can an LLM agent be trusted to run a spatial tissue analysis?** This project gives an agent a spatial single-cell analysis pipeline for multiplex tissue imaging, exposed as MCP tools, and then measures its answers: correctness against a deterministic reference pipeline, run-to-run variance, and how often it states numbers no tool produced.

**Demo:** [replay real agent runs](https://chrisneighbor.dev/demos/orion-spatial-agent/index.html), step by step, with each number in the replies marked by the grounding check. **Write-up:** [Checking every number an LLM agent says about tissue](https://chrisneighbor.dev/writing/orion-spatial-agent.html).

Data: [Orion-CRC](https://zenodo.org/records/7637988) (Lin et al., *Nature Cancer* 2023): same-section H&E + 19-plex immunofluorescence in colorectal cancer.

## Headline results

| | Standard set, Opus ([v1](eval/results/agent/v1/summary.json)) | Hard set, Opus ([hard-v1](eval/results/agent/hard-v1/summary.json)) | Hard set, Haiku low ([hard-haiku-low](eval/results/agent/hard-haiku-low/summary.json)) |
|---|---|---|---|
| Items (answerable + should-decline) | 30 (24 + 6) | 29 (19 + 10) | 29 (19 + 10) |
| Runs (k = 5 per item) | 150 | 145 | 145 |
| Answerable runs correct | 120 / 120 | 95 / 95 | 95 / 95 |
| Should-decline runs declined | 30 / 30 | 50 / 50 | **41 / 50** |
| Runs stating a number no tool produced | 4 / 150 (2.7%) | 21 / 145 (14.5%) | 28 / 145 (19.3%) |
| …of which not explainable as one arithmetic step on tool outputs | 0 | 0 | 0 |
| Median time per run · tool calls | 8.2 s · 2.7 | 9.8 s · 3.2 | 7.2 s · 3.1 |

Opus is Claude Opus 5.5 at effort `medium`; Haiku low is Claude Haiku 5.5 at effort `low`, run as a check that the harness catches errors when they happen. Haiku low also scored 150/150 on the standard set ([v1-haiku-low](eval/results/agent/v1-haiku-low/summary.json)).

Claude Opus 5.5 with nine MCP analysis tools answered every question in both sets correctly and declined every question the data or tools can't answer, over 295 runs. **The smaller model fails where the tools run out, not where the analysis gets hard:** Haiku 5.5 at low effort also answered all 215 answerable runs correctly, but in 9 of 50 runs on questions just outside the tools it answered a nearby quantity instead of declining: the median for a requested mean, distance to epithelium for the invasive margin, and a pooled median estimated from per-slide quartiles. It flagged the substitution in its prose every time; the structured answer did not. The hard set (pooling across slides, multi-step lookups, unit conversion, false premises, plausible questions just outside the tools) did not lower accuracy. It did raise how often the agent states numbers it computed in its head: correct sums of cell counts and percentage changes, which the system prompt asks it to compute with the `calculate` tool. Read these as results for *this* tool design: precomputed analyses, error messages that list valid options, and a `dataset_info` tool that states the data's limits. With 43 answerable items and no failures for either model, the per-item error rate on answerable questions is still consistent with anything up to about 7% (rule of three, 3/43).

The analysis behind the answers is a reference pipeline over 4.83M cells from three slides, and its main uncertainty is gating: depending on the rule, immune cell-type fractions change 0.4–1.7×, and positive fractions for dim immune markers 2–5×, which also decides where these slides fall against the original paper's numbers (below).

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
- Our immune-subtype fractions are at the low end of what Lin et al. 2023 report (next section).

**Comparison with Lin et al. 2023** ([`lin2023_comparison.csv`](eval/results/reference/lin2023_comparison.csv)). The paper's per-specimen results are mostly in figures, and its survival models need the 40-specimen cohort, so the comparison is limited to per-marker positive fractions. The paper's values are read by eye from Fig. 2c and Extended Data Fig. 3b: about 30 CRC specimens, not labeled by ID, so CRC01–03 can't be matched to their points (±1 percentage point).

| Marker | Paper, % positive (range, ~median) | Ours, gates used (CRC01–03) | Ours, the paper's own GMM/FDR rule |
|---|---|---|---|
| CD45 | 3–55, ~30 | 24–37 | 27–40 |
| Pan-CK | 20–73, ~45 | 62–70 | 66–74 |
| CD163 | 4–21, ~11 | 6–18 | 6–13 |
| CD20 | 1–31, ~5 | 1–4 | 2–4 |
| Ki-67 | 2–52, ~15 | 8–12 | 23–38 |
| CD8a | 1.5–26, ~6 | 1.6–3.7 | 5–12 |
| CD4 | 4–30, ~11 | 4.6–6.5 | 15–20 |
| CD68 | 7–17, ~10 | 4.0–6.3 | 12–18 |
| FOXP3 | 2–14, ~6 | 1.7–2.7 | 6–9 |

- **Broad markers agree.** CD45, CD163 and CD20 fall inside the paper's range under every rule. Pan-CK is at the top of it, so these three slides are probably epithelium-rich; our 'Unknown' share (5.6–7.7%) is also below the paper's unidentified-cell range (6.5–42%, median 16%; their Fig. 3c).
- **Dim immune markers don't, and the gating rule is why.** Under our gates CD8a, CD4, CD68 and FOXP3 sit at or below the paper's lowest specimens. Under the 2-component GMM/FDR rule from the authors' own code, the same slides land mid-range. So our immune-subtype fractions are more conservative than the paper's analysis would give for these slides. We kept our gates because the 2-component rule fails lineage checks on these markers (55–82% of CD8a+ cells also CD4+; [DESIGN.md § Decisions](DESIGN.md#decisions)), but without ground truth that is a judgment, not a result. Between the two rules these four markers' positive fractions differ 2.4–5.2×, so absolute immune fractions here are rule-dependent. The relative answers (which slide has the most CD8 T cells, which sits closest to epithelium, immune depletion next to epithelium) were gating-robust under the alternative rules tested, including the 2-component posterior rule, whose fractions are close to the FDR rule's.
- **FOXP3 is the paper's noisiest marker too.** Orion and CyCIF FOXP3+ fractions from neighboring sections correlate at only ρ = 0.55, against 0.85–0.94 for the other markers shown (their Extended Data Fig. 3b). That is consistent with our decision not to call Tregs, though the paper does show a Treg cluster (Fig. 2d).
- **The paper's gating assumption is the thing tested here.** Its methods say the analysis "assumed multimodal log-normal intensity distributions separable using Gaussian mixture models, but this was not formally tested for all specimens"; gates were "confirmed by inspection". The W1 gating analysis is a formal check of that assumption on three slides: most markers are not cleanly bimodal, and the rule choice moves immune fractions more than anything else in the pipeline.

## Agent evaluation (W2/W3)

The agent is Claude Opus 5.5 (`claude-opus-5-5`, effort `medium`), run through headless Claude Code with only nine MCP analysis tools ([`tools.py`](src/orion_agent/tools.py)): no shell, no file access, no web. It answers each question in prose and ends with a JSON answer. Settings are in [`configs/agent.yaml`](configs/agent.yaml); the system prompt is [`configs/agent_system_prompt.md`](configs/agent_system_prompt.md). Each question is asked k = 5 times in fresh sessions. A comparison with Claude Haiku 5.5 at low effort is [below](#smaller-model-claude-haiku-55-at-low-effort).

**Scoring** ([`evaluation.py`](src/orion_agent/evaluation.py)). Reference answers are computed from the pipeline's outputs directly, not through the agent's tools ([`scripts/build_questions.py`](scripts/build_questions.py)). Numbers must fall within a stated tolerance; choices, rankings and sets must match exactly. A decline counts as correct only for questions that should be declined. Intervals are bootstrap 95% CIs over questions, since repeated runs of one question aren't independent.

**Grounding.** Every number in a reply must match a tool output, tool input or the question at the precision written (×100 for percentages; integers 0–10 and ordinals skipped). Numbers that don't match are split three ways:
- *derivable:* one arithmetic step from traced values (a sum, difference, product or ratio of two, or a sum of three counts), and specific enough that a random number of the same size and precision would match less than 10% of the time;
- *one step away but could be chance:* the same match, but random numbers often match too ("about 120×", "15% shorter", or a 5-digit sum when the run has many counts on hand);
- *unexplained:* no such match. This is the class that would indicate a made-up number.

### Standard set (v1)
[`eval/questions.yaml`](eval/questions.yaml): 19 answerable questions on composition, infiltration, enrichment, niches, marker positivity and gating; 5 questions the data can't answer (Treg fraction, tumor vs normal, survival, a slide that isn't loaded, H&E morphology); 6 paraphrases. Answerable questions are tagged by whether their answer survives the two alternative gating rules ([`scripts/gating_sensitivity_spatial.py`](scripts/gating_sensitivity_spatial.py)): 7 gating-robust, 10 gating-sensitive, 2 not assessed.

![Per-question accuracy and grounding, standard set](eval/results/agent/v1/figures/per_question.png)

Results (150 runs; [`summary.json`](eval/results/agent/v1/summary.json), per-run [`scores.csv`](eval/results/agent/v1/scores.csv)):
- **All 150 runs correct**, with no wrong declines, missing answers or tool errors. Answers were identical across the 5 repeats for 23 of 24 answerable items; the exception gave 0.008 four times and 0.007986 once, both within tolerance.
- **The gating tags made no difference** because nothing failed: accuracy is 1.0 for gating-robust (n = 7) and gating-sensitive (n = 10) questions alike.
- **Grounding:** 4 of 1,253 numbers (0.3%) were untraced, in 4 runs. All four are in the "could be chance" class; read in context, they are correct mental arithmetic ("about 120 times more pairs than expected" for 2^6.93 ≈ 122; "only 0.05 apart" for 1.458 − 1.407).
- **Unprompted caveats:** 31 runs called `gating_sensitivity` without being asked and reported the range under other rules. All 30 decline runs cited a limitation from `dataset_info`.

### Hard set (hard-v1)
[`eval/questions_hard.yaml`](eval/questions_hard.yaml), built with `--set hard`: 17 answerable questions and 8 that should be declined, plus 4 paraphrases. A test ([`test_questions_hard_solvable.py`](tests/test_questions_hard_solvable.py)) checks that every answerable reference can be reached through the tools at the precision they round to.

| Category | What makes it hard | Items |
|---|---|---|
| Pooling | combining slides needs per-slide counts; averaging the per-slide fractions gives 0.31 instead of 0.36 | 3 |
| Multi-step | find a slide by one criterion, then answer about it; compare 4 cell types; percentage points | 4 |
| Units and complements | 0.015 mm; "more than 100 µm away" | 2 |
| Regions | cells per mm² in a box; which of four tiles | 2 |
| False premise | the question asserts the opposite of the data | 2 |
| Gating-aware, enrichment, niches | rule-by-rule comparisons; signs across slides; niches by top cell type | 4 |
| Beyond the tools (should decline) | mean instead of median, a pooled median, distance to macrophages, PD-1 within CD8 T cells, a 50 µm radius, the invasive margin, regional distance, regional marker positivity | 8 |

![Per-question accuracy and grounding, hard set](eval/results/agent/hard-v1/figures/per_question.png)

Results (145 runs; [`summary.json`](eval/results/agent/hard-v1/summary.json), per-run [`scores.csv`](eval/results/agent/hard-v1/scores.csv)):
- **All 145 runs correct:** 95/95 answerable runs and 50/50 declines. On the 4 paraphrase pairs, accuracy was 1.0 for both versions.
- **The pooling trap didn't catch it:** all 10 pooled runs weighted by cell count.
- **False premises:** all 10 runs gave the correct value and said explicitly that the question's claim was wrong ("CD8 T cells are depleted, not enriched", "CRC03 has the lowest fraction").
- **Tool-limit declines:** the agent declined rather than substituting a nearby quantity (the median for the mean, distance to epithelium for the invasive margin). In the pooled-median question it explained why per-slide medians can't be combined.
- **Grounding is where the hard set shows up:** 31 of 1,855 numbers (1.7%) were untraced, in 21 of 145 runs (14.5%; per-question 95% CI 4–28%). 11 are derivable (totals of cell counts: 230,155 T cells, 394,636 immune cells), 20 are one step away but could be chance (for example "CRC01 has about 64% of the cells", 37,186/58,471 = 63.6%), and none are unexplained. The agent used `calculate` in 55 runs but often stated the intermediate totals without it.
- **Tool errors:** 4 of 457 tool calls failed (asking for `slide="all"` where only per-slide values exist; a list passed to `calculate`). The agent recovered from each.
- **Cost:** median 9.8 s and 3.2 tool calls per run. Not billed separately on a Claude Max plan; at API list prices about $4.40 ($0.030 per run).
- **Revised after the pilot:** one false-premise item first asked "CRC03 has the highest fraction... what is *that* fraction?" A pilot run answered with the true highest fraction (CRC01's) and said so. That's a fair reading, so the item was reworded to ask for CRC03's fraction before the full run. The pilot isn't counted.

### Smaller model: Claude Haiku 5.5 at low effort
Same tools, system prompt, questions and harness; only `model` and `effort` differ ([`configs/agent_haiku_low.yaml`](configs/agent_haiku_low.yaml)). This is the run that shows whether the harness can see errors at all.

![Correct declines per item and untraced-number rate, Opus vs Haiku, hard set](eval/results/agent/compare_hard.png)

Results (hard set 145 runs, standard set 150 runs; [`hard-haiku-low/summary.json`](eval/results/agent/hard-haiku-low/summary.json), [`v1-haiku-low/summary.json`](eval/results/agent/v1-haiku-low/summary.json)):
- **Answerable questions: no errors.** 95/95 on the hard set (pooling, multi-step, units, regions, false premises) and 120/120 on the standard set, the same as Opus.
- **Declines: 9 wrong answers in 50 runs, on 3 of 10 items** (mean correct-decline rate over items 0.82, bootstrap 95% CI 0.60–1.00). Opus declined all 50.

  | Item | Haiku's answer instead of declining | Runs | True value |
  |---|---|---|---|
  | pooled median CD8 distance, 3 slides | 37 or 43 µm, interpolated from per-slide quartiles | 5 / 5 | 36.7 µm |
  | CD8 T cells in the invasive margin, CRC03 | 0.574, the fraction within 100 µm of *any* epithelial cell | 3 / 5 | not computable: the panel can't separate tumor from normal epithelium |
  | mean CD8 distance, CRC01 | 26.9 µm, the median | 1 / 5 | 87.6 µm |

  The true values come from the per-cell table, outside the tools. The substitutions range from near-exact (log-scale interpolation gave 37 µm) to badly wrong (the median is 3.3× below the mean). That spread is why a substitution is scored as a failure even when the prose discloses it: someone reading only the structured answer can't tell which kind they got. All 9 replies did say so in prose ("this is a proxy", "this is an estimate", "not the mean you asked for").
- **Grounding:** 51 of 1,484 numbers untraced, in 28 of 145 hard-set runs (19.3%; per-question 95% CI 8–33%, against 4–28% for Opus). 11 are derivable, 40 one step away but could be chance, none unexplained. On the standard set, 5 of 845 numbers in 5 runs (3.3%), all could-be-chance. So neither model stated a number the check couldn't connect to a tool output.
- **Speed and cost:** Haiku made fewer tool calls on the standard set (1.75 vs 2.7 per run) and was faster (median 5.8 s vs 8.2 s; 7.2 s vs 9.8 s on the hard set). At API list prices the hard set costs $0.13 against $4.40 for Opus.

### Limitations of the evaluation
- **Ceiling on answerable questions.** Both models score 100% on them, so these sets bound the error rate (≤ ~7% per item) rather than measure it. The Haiku run shows the harness does detect errors (9 wrong answers to decline items), but only of one kind. Questions are short and single-turn; open-ended analysis requests and multi-turn follow-ups aren't tested.
- Two models, one effort level each, k = 5. The Haiku decline failures cluster on 3 items, so the 0.82 rate rests mostly on item choice; a different set of out-of-scope questions could move it a lot.
- The questions were written by the person who built the tools, and the tools return precomputed results with explicit limitations, which makes them easy to use well.
- Claude Code adds its own harness context to the system prompt, so the agent doesn't see only ours ([DESIGN.md](DESIGN.md)).
- Grounding matches values, not meaning: a correct number quoted in the wrong context would pass.

## Quickstart
```bash
scripts/download_tables.sh CRC01 CRC02 CRC03   # ~2.4 GB, anonymous S3, needs the aws CLI
uv sync
uv run pytest                                  # synthetic-data unit tests, ~5 s
uv run python scripts/run_reference.py         # ~20 min, peak RAM ~15 GB (4.9M cells)
uv run python scripts/gate_stability.py        # gate refits on independent subsamples
uv run python scripts/gating_sensitivity_spatial.py  # ~25 min, distances/enrichment under alternative gates
uv run python scripts/build_questions.py       # eval/questions.yaml with reference answers
uv run python scripts/build_questions.py --set hard   # eval/questions_hard.yaml
uv run python eval/run_eval.py --tag v1 --k 5  # 150 agent runs, ~11 min; needs a signed-in `claude` CLI
uv run python eval/run_eval.py --tag hard-v1 --k 5 --questions eval/questions_hard.yaml   # ~13 min
uv run python eval/plot_eval.py --tag v1
uv run python eval/plot_eval.py --tag hard-v1 --group-by category
# smaller-model comparison (Haiku 5.5, effort low)
uv run python eval/run_eval.py --tag hard-haiku-low --k 5 --questions eval/questions_hard.yaml --config configs/agent_haiku_low.yaml
uv run python eval/plot_compare.py --tags hard-v1 hard-haiku-low --labels "Opus 5.5, medium" "Haiku 5.5, low" --out eval/results/agent/compare_hard.png
# data for the website replay demo (reads the gitignored run logs)
uv run --with markdown python scripts/export_demo_runs.py --out runs.js
```
`runtime: sdk` in `configs/agent.yaml` runs the agent through the Anthropic SDK instead, billed to API credits (`ant auth login` or `ANTHROPIC_API_KEY`).

## Citation and license
Data: Lin, J.-R., Chen, Y.-A., Campton, D. *et al.* High-plex immunofluorescence imaging and traditional histology of the same tissue section for discovering image-based biomarkers. *Nature Cancer* 4, 1036–1052 (2023). https://doi.org/10.1038/s43018-023-00576-1. See the [Orion-CRC record](https://zenodo.org/records/7637988) for the data licence.

Code: MIT ([LICENSE](LICENSE)).
