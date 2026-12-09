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
2026-12-08: scaffold only (DESIGN, download script, empty package). Next: milestone W1 in DESIGN.md.
