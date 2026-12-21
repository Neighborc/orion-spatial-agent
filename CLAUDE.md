# CLAUDE.md: orion-spatial-agent

Read `DESIGN.md` first: goal, data facts, architecture, evaluation, milestones.

## Purpose
Portfolio project for a computational-biology / AI-for-science job search (target: the OHSU QBI Lab, which works on virtual staining, spatial analysis and agentic AI). It must survive review by a computational pathologist: honest statistics, reproducible from a clean clone, every reported number traceable to a results file.

## Conventions
- **Reference pipeline first, agent second.** `src/orion_agent/pipeline/` is deterministic and unit-tested; the agent only calls it through MCP tools. Reference answers in `eval/` come from the pipeline, never from the LLM.
- **Data never enters git.** `data/` is gitignored; fetch with `scripts/download_tables.sh`. Commit only small result summaries and figures (<300 KB each).
- Seeds and every choice that affects numbers (gating thresholds, normalization, k for neighborhoods) live in config files, and are recorded in each results manifest.
- Python via **uv**. Windows machine with an RTX 5070 Ti, though v1 is CPU-only (tables). If `.venv\Scripts\python.exe` is blocked by Windows App Control, see the `windows-venv-blocked-launcher` skill.
- Use current Claude model IDs (check the `claude-api` skill); don't hard-code old ones.
- Evaluation language: report variance and n with every number; say "consistent with" rather than "proves".
- Before going public, run the `portfolio-repo-publish` skill.

## Status
- 2026-12-08: scaffold only (DESIGN, download script, empty package).
- 2026-12-09: W1 done. (Lin et al. 2023 comparison added 2026-12-14 from a local copy of the PDF, which must not be committed; the paper isn't fetchable from here.) The pipeline and its tests are in `pipeline/`. Results are in `eval/results/reference/`, from `scripts/run_reference.py` (~20 min) and `scripts/gate_stability.py` (~25 min). Gating is per-marker; there is no Treg class; W2 questions are tagged gating-robust or gating-sensitive (DESIGN.md § Decisions). Next: W2 (MCP server + agent).
- 2026-12-14: W2/W3 code done: MCP server (`mcp_server.py`, tools in `tools.py`), agent (`agent.py` SDK loop, `agent_cc.py` headless Claude Code on the Max plan; `runtime` in `configs/agent.yaml`), questions (`scripts/build_questions.py` -> `eval/questions.yaml`, references from pipeline outputs, gating tags from `scripts/gating_sensitivity_spatial.py`), harness (`eval/run_eval.py`, scoring and grounding in `evaluation.py`, figure `eval/plot_eval.py`). Next: full run (k = 5), README results section.
- 2026-12-14: eval run `v1` (k = 5, 150 runs, Claude Code on Max): every run correct, grounding 4/1,253 numbers untraced (all mental arithmetic). Results in `eval/results/agent/v1/`, README updated. The set is at ceiling; next: a harder question set (multi-step, `calculate`, ambiguous wording), the Lin et al. comparison is done (README).
- 2026-12-14: hard question set (`--set hard`, `eval/questions_hard.yaml`) run as `hard-v1` (k = 5, 145 runs): all correct again; untraced numbers rose to 14.5% of runs, none unexplained (grounding now splits derivable / could-be-chance / unexplained). README rewritten as a results report with a headline table. Next: weaker-model or low-effort run to show the harness detects errors; then `portfolio-repo-publish`.
- 2026-12-20: repo public (github.com/Neighborc/orion-spatial-agent). Smaller-model run (Haiku 5.5, effort low; `configs/agent_haiku_low.yaml`): 215/215 answerable correct, but 9/50 hard-set decline runs answered a nearby quantity (pooled median, invasive margin, mean); figure from `eval/plot_compare.py`. Blog post in `blog/`.
- Only one session should run the pipeline at a time: runs share `eval/results/reference/` and `outputs/`, and a second run wipes the first's results.

## Gotchas
- Windows Smart App Control blocks some freshly released wheels: pins are in `pyproject.toml [tool.uv]`, and `orion_agent._compat.import_scimap()` is the only way to import scimap. See the `windows-venv-blocked-launcher` skill.
- Full 3-slide run: about 4.9M cells. Phenotyping runs per slide to keep peak RAM manageable on a 32 GB machine.
