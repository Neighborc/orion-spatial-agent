# Checking Every Number an LLM Agent Says About Tissue

*I gave Claude a spatial single-cell analysis pipeline for 4.83 million cells of colorectal cancer tissue, asked it 59 questions five times each, and checked every answer against a deterministic reference and every number in its replies against its tool outputs. The strong model never got an answerable question wrong. The interesting result came from the weaker one, and it wasn't where I expected.*

---

Agentic AI for biology is easy to demo and hard to trust. A chat transcript where an agent loads a dataset, calls a few functions and writes a confident paragraph about T-cell infiltration looks like analysis. Whether it *is* analysis depends on questions a demo doesn't answer. Was the number right? Would it say the same thing on a second run? Did it compute that figure, or produce something plausible? And when the tools can't answer the question, does it say so, or answer a slightly different question without telling you?

This project is an attempt to answer those questions on real data, with statistics a computational pathologist wouldn't wave away. The code, results files and figures are all in the [repository](https://github.com/Neighborc/orion-spatial-agent); every number below comes from a file there. You can also [replay real agent runs](https://chrisneighbor.dev/demos/orion-spatial-agent/index.html) step by step, with every number in each reply marked by what the grounding check found.

## The data and the reference pipeline

The data is [Orion-CRC](https://zenodo.org/records/7637988) from Lin et al. (*Nature Cancer*, 2023): whole-slide colorectal cancer sections imaged with 19-plex immunofluorescence and H&E on the *same* section. I used the published single-cell tables for three slides, CRC01–03: 4.83 million cells after QC.

Before any agent touched it, I built a deterministic, unit-tested reference pipeline: QC, per-slide gating of each marker into positive and negative, hierarchical cell phenotypes with scimap, then spatial statistics. Those are neighborhood enrichment against a label-permutation null, distance from each cell to the nearest epithelial cell, and k-means cellular niches. Every choice that changes a number lives in a config file, and every run writes a manifest with the config hash, git commit and input-file checksums.

![Cell-type composition per slide](../eval/results/reference/figures/composition.png)

Building the reference was its own lesson, and the most important finding in it has nothing to do with LLMs: **gating is the largest source of uncertainty in the analysis.** Most marker intensity distributions on these slides aren't cleanly bimodal, and the automatic rules disagree. Per-cell labels from scimap's default Gaussian-mixture rule agree with the gates I ended up using on only 67–74% of cells. Depending on the rule, immune cell-type fractions move 0.4–1.7×, and positive fractions for dim immune markers move 2–5×. Refitting gates on independent subsamples moves any marker by at most 1.7 percentage points, so the *choice of rule* matters far more than sampling noise.

Without ground truth, I chose between rules with lineage-consistency checks. FOXP3+ cells should be CD3e+, for example, and CD20+ cells shouldn't be. The same checks showed that FOXP3 isn't usable for calling regulatory T cells on these slides: only 58–78% of FOXP3+ cells are CD3e+. So there's no Treg class. Lin et al. report that FOXP3 is their noisiest marker too, with Orion and CyCIF FOXP3 fractions from neighboring sections correlating at only ρ = 0.55.

This matters for the agent evaluation. A question whose answer flips under a different gating rule isn't a good test of the agent, so every question is tagged gating-robust or gating-sensitive using two alternative rules.

![Neighborhood enrichment](../eval/results/reference/figures/enrichment.png)

The spatial biology is consistent across slides in direction and different in degree. Immune cells are under-represented next to epithelium on all three. Slides differ a lot in how close CD8 T cells sit to it: median distance is 27 µm on CRC01 against 57 µm and 78 µm on CRC02 and CRC03.

## The agent

The agent is Claude Opus 5.5 at effort `medium`, run through headless Claude Code with **only** nine MCP analysis tools. It has no shell, no file access and no web. The tools return precomputed results from the reference pipeline: composition, distances, enrichment, niches, marker positivity, a gating-sensitivity lookup, a `calculate` tool for arithmetic, and a `dataset_info` tool that states what the data can't tell you. That last one lists no tumor/normal annotation, no survival data and no usable Treg marker. Each question gets a fresh session; the agent answers in prose and ends with a JSON answer.

Reference answers are computed from the pipeline's outputs directly with pandas, *not* through the agent's tools. That way a bug in a tool can't make the agent and the reference agree by accident.

## How it's scored

Three things are checked for every run:

1. **Correctness.** Numbers must fall within a stated tolerance; choices, rankings and sets must match exactly. Some questions *should* be declined because the data can't answer them, and declining those is the correct answer. Declining an answerable question is an error.
2. **Repeatability.** Every question runs k = 5 times. Confidence intervals are bootstrapped over *questions*, not runs, because five runs of one question aren't independent.
3. **Grounding.** Every number in the reply must trace to a tool output, a tool input or the question itself, at the precision written. This is the check I cared most about, and it took the most iterations to get right.

The first version of the grounding check flagged "25th percentile" as an untraced number. It also flagged "20" when the 20 appeared only inside a JSON key (`fraction_within_20um`). Once those false positives were gone, the remaining untraced numbers were mostly mental arithmetic: a total of cell counts, a percentage change. So untraced numbers are split three ways:

- **derivable:** one arithmetic step from traced values, and specific enough that a random number of the same size and precision would match less than 10% of the time;
- **one step away but could be chance:** "about 120× more pairs than expected" matches 2^6.93 ≈ 122, but almost any number near 120 would match something;
- **unexplained:** no match at all. This is the class that would indicate a made-up number.

The chance test turned out to be essential. Without it, coarse numbers like "about 120×" match some combination of tool values nearly every time. The "explained" rate would then look reassuring while meaning nothing.

## Two question sets

The **standard set** has 19 answerable questions on composition, infiltration, enrichment, niches and gating; 5 the data can't answer (Treg fraction, tumor vs normal, survival, a slide that isn't loaded, H&E morphology); and 6 paraphrases. Opus answered all 150 runs correctly, with identical answers across repeats for 23 of 24 answerable items. It ran the gating-sensitivity tool unprompted in 31 runs. Only 4 of 1,253 numbers were untraced, all correct mental arithmetic.

That's a ceiling, and a ceiling doesn't tell you much. So I built a **hard set** designed around the mistakes I'd expect a careful-sounding analyst to make:

- **Pooling.** Combining slides needs per-slide cell counts. Averaging the per-slide fractions gives 0.31 instead of the correct 0.36.
- **Multi-step questions.** Find a slide by one criterion, then answer a question about it.
- **Units and complements:** 0.015 mm; "more than 100 µm away".
- **Regions:** cells per mm² in a box.
- **False premises:** questions that assert the opposite of what the data shows.
- **Questions just outside the tools:** a mean when the tools report medians, a pooled median, the invasive margin, PD-1 positivity within CD8 T cells, a 50 µm radius. These *sound* answerable, and a nearby quantity is always available.

A test checks that every answerable hard question can actually be solved through the tools at the precision they report, so a failure would be the agent's, not the question's.

![Per-question accuracy and grounding, hard set](../eval/results/agent/hard-v1/figures/per_question.png)

Opus answered all 145 hard-set runs correctly. It weighted pooled fractions by cell count every time, and it corrected both false premises explicitly in all 10 runs ("CD8 T cells are depleted, not enriched"). On the pooled-median question it explained why per-slide medians can't be combined. What the hard set *did* change was grounding. Untraced numbers rose from 2.7% of runs to 14.5%: totals like "230,155 T cells", which the system prompt asks the agent to compute with `calculate`. All were correct, and none was unexplained.

## Does the harness catch anything?

A 100% score from an evaluation raises an obvious question: would it notice a failure? With 43 answerable items and no errors, the rule of three still allows a per-item error rate up to about 7%. So I reran both sets with exactly the same tools, prompt and harness on a much smaller and cheaper configuration: **Claude Haiku 5.5 at effort `low`**.

I expected it to fall into the pooling trap or the false premises. It didn't. Haiku answered **all 215 answerable runs correctly**, in both sets. Where it failed was somewhere else entirely.

![Correct declines per item and untraced-number rate, Opus vs Haiku](../eval/results/agent/compare_hard.png)

On the questions just outside the tools, Haiku answered a nearby quantity instead of declining in **9 of 50 runs**, all on 3 of the 10 items:

| Question | What Haiku answered instead | Runs | True value |
|---|---|---|---|
| pooled median CD8 distance, 3 slides | 37 or 43 µm, interpolated from per-slide quartiles | 5 / 5 | 36.7 µm |
| CD8 T cells in the invasive margin, CRC03 | 0.574, the fraction within 100 µm of *any* epithelial cell | 3 / 5 | not computable: the panel can't separate tumor from normal epithelium |
| mean CD8 distance, CRC01 | 26.9 µm, the median | 1 / 5 | 87.6 µm |

(The true values come from the per-cell table, outside the agent's tools.)

Two things about these failures are worth saying.

First, **Haiku disclosed every substitution in its prose**: "this is a proxy, not a true invasive-margin measurement", "not the mean you asked for", "treat this as an estimate". Only the structured answer was wrong. If a person reads every reply, they'd catch these. If the agent's answers feed a table, a dashboard or another agent, the caveat is gone.

Second, **the substitutions range from near-exact to badly wrong.** Interpolating quartiles on a log scale gave 37 µm for a true pooled median of 36.7. Linear interpolation gave 43, 17% high. Reporting the median as the mean was 3.3× too low, because these distance distributions have long right tails. That spread is the argument for scoring a disclosed substitution as a failure: from the answer alone you can't tell which kind you got.

Grounding moved in the same direction but stayed clean. Haiku stated untraced numbers in 19.3% of hard-set runs against 14.5% for Opus (per-question 95% CIs 8–33% and 4–28%, so they overlap a lot). None of the untraced numbers in either model's runs was unexplained.

For cost: on a Claude Max plan these runs aren't billed separately. At API list prices the hard set costs $4.40 with Opus and $0.13 with Haiku.

## What I take from it

- **For this tool design, the hard part isn't the analysis.** With precomputed results and error messages that list valid options, both models handled pooling, unit conversion, multi-step lookups and false premises perfectly. The failures came where a tool *almost* answers the question.
- **Declining is a capability, and it degrades first.** A weaker configuration answered nearby questions instead of saying "the tools can't do that". It was honest in prose and wrong in structure. An evaluation that only scores answerable questions would have given Haiku and Opus the same accuracy.
- **Number-level grounding is checkable and worth doing**, but only with a chance baseline. Matching "about 120" against a pool of tool values proves nothing without one.
- **The biggest scientific uncertainty is upstream of the agent.** The gating rule moves immune fractions more than any other choice in the pipeline. An agent can be perfectly faithful to its tools and still report numbers that depend heavily on a gating choice. That's why the tool surfaces gating sensitivity, and why the agent used it unprompted.

## Limitations

These results are for *this* tool design: short single-turn questions, tools that return precomputed analyses, and a `dataset_info` tool that spells out the data's limits. Open-ended analysis requests and multi-turn follow-ups aren't tested. I wrote the questions and the tools, which makes the tools easy to use well. Both models score 100% on answerable questions, so those numbers bound the error rate rather than measure it. Haiku's 0.82 correct-decline rate rests on three items, and a different set of out-of-scope questions could move it a lot. Grounding matches values, not meaning: a correct number quoted in the wrong context would pass. And three slides are a description, not a population estimate.

The next version should test open-ended requests, where the agent has to pick the analysis itself, and tools that can fail. Those are the places this design deliberately made easy.

---

*Code, results and reproduction steps: [github.com/Neighborc/orion-spatial-agent](https://github.com/Neighborc/orion-spatial-agent). Data: Lin, J.-R. et al. High-plex immunofluorescence imaging and traditional histology of the same tissue section for discovering image-based biomarkers. Nature Cancer 4, 1036–1052 (2023).*
