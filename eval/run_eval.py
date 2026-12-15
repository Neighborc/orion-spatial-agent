"""Run the agent evaluation: every question k times, then score and summarize.

    uv run python eval/run_eval.py --tag pilot --k 1 --only comp_cd8_frac decline_treg
    uv run python eval/run_eval.py --tag v1 --k 5          # the full run (~150 agent runs)
    uv run python eval/run_eval.py --tag v1 --score-only   # re-score saved logs

Each run's full log (every API and tool call) is saved to runs/<tag>/logs/ (gitignored: it
holds local paths and is large). A rerun with the same tag skips runs whose log exists, so an
interrupted evaluation resumes. Committable results go to eval/results/agent/<tag>/:
scores.csv (one row per run), per_question.csv, summary.json, manifest.json.

Every run calls Claude: with `runtime: claude_code` (configs/agent.yaml) on the signed-in
Claude Code plan, counting toward its usage limits; with `runtime: sdk`, billed to API credits.
Use --dry-run to print the plan and a cost estimate from an earlier run's average, without
calling anything.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

from orion_agent.agent import AGENT_CONFIG, load_agent_config, run_agent
from orion_agent.config import REPO_ROOT
from orion_agent.evaluation import per_question, score_run, summarize

QUESTIONS = REPO_ROOT / "eval" / "questions.yaml"


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "configs", "eval"],
                               cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def prompt_for(q: dict) -> str:
    return f"{q['text']}\n\n{q['format']}"


async def run_all(items: list[dict], k: int, cfg: dict, logdir: Path, concurrency: int,
                  seed: int) -> None:
    jobs = [(q, r) for q in items for r in range(k)
            if not (logdir / f"{q['id']}__r{r}.json").exists()]
    # Shuffle (seeded) so that time-of-day / rate-limit effects don't line up with questions.
    random.Random(seed).shuffle(jobs)
    print(f"{len(jobs)} runs to do ({len(items) * k - len(jobs)} already logged)", flush=True)
    sem, done = asyncio.Semaphore(concurrency), 0

    async def one(q: dict, r: int) -> None:
        nonlocal done
        async with sem:
            log = await run_agent(prompt_for(q), cfg)
        d = log.to_dict() | {"question_id": q["id"], "repeat": r}
        (logdir / f"{q['id']}__r{r}.json").write_text(json.dumps(d, indent=1, default=str),
                                                      encoding="utf-8")
        done += 1
        print(f"[{done}/{len(jobs)}] {q['id']} r{r}: {log.stop} "
              f"{len(log.tool_calls)} tools {log.duration_s}s"
              + (f" ERROR {log.error}" if log.error else ""), flush=True)

    await asyncio.gather(*(one(q, r) for q, r in jobs))


def score_logs(items: list[dict], logdir: Path) -> pd.DataFrame:
    qmap = {q["id"]: q for q in items}
    rows = []
    for f in sorted(logdir.glob("*.json")):
        log = json.loads(f.read_text(encoding="utf-8"))
        if log["question_id"] in qmap:
            rows.append(score_run(qmap[log["question_id"]], log) | {"repeat": log["repeat"],
                                                                     "run_id": log["run_id"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="name of this evaluation run")
    ap.add_argument("--k", type=int, default=5, help="runs per question")
    ap.add_argument("--only", nargs="*", help="question ids (default: all)")
    ap.add_argument("--concurrency", type=int, default=2,
                    help="parallel runs (keep low on a plan: usage limits are shared)")
    ap.add_argument("--seed", type=int, default=0, help="run-order shuffle seed")
    ap.add_argument("--config", default=str(AGENT_CONFIG))
    ap.add_argument("--questions", default=str(QUESTIONS))
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    qtext = Path(args.questions).read_text(encoding="utf-8")
    items = yaml.safe_load(qtext)
    if args.only:
        unknown = set(args.only) - {q["id"] for q in items}
        if unknown:
            sys.exit(f"unknown question ids: {sorted(unknown)}")
        items = [q for q in items if q["id"] in args.only]
    cfg = load_agent_config(args.config)
    logdir = REPO_ROOT / "runs" / args.tag / "logs"
    resdir = REPO_ROOT / "eval" / "results" / "agent" / args.tag
    logdir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        n = len(items) * args.k
        prior = sorted(REPO_ROOT.glob("eval/results/agent/*/summary.json"))
        key = ("list_price_equivalent_usd" if cfg.get("runtime") == "claude_code"
               else "estimated_cost_usd")
        per_run = [s[key]["per_run"] for s in (json.loads(p.read_text()) for p in prior)
                   if key in s]
        est = f"~${n * sum(per_run) / len(per_run):.0f}" if per_run else "unknown (no prior run)"
        what = ("API list-price equivalent (not billed on a plan)"
                if key.startswith("list") else "estimated API cost")
        print(f"{len(items)} questions x k={args.k} = {n} runs with {cfg['model']} "
              f"(effort {cfg['effort']}, runtime {cfg.get('runtime', 'sdk')}); {what} {est}")
        return
    if not args.score_only:
        t0 = time.time()
        asyncio.run(run_all(items, args.k, cfg, logdir, args.concurrency, args.seed))
        print(f"runs finished in {time.time() - t0:.0f}s", flush=True)

    scores = score_logs(items, logdir)
    if scores.empty:
        sys.exit("no logs to score")
    resdir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(resdir / "scores.csv", index=False)
    per_question(scores, items).to_csv(resdir / "per_question.csv", index=False,
                                       float_format="%.4f")
    summary = summarize(scores, items, cfg.get("price_per_mtok"))
    (resdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tag": args.tag, "k": args.k,
        "git_commit": git_commit(),
        "questions_sha256": hashlib.sha256(qtext.encode("utf-8")).hexdigest(),
        "question_ids": [q["id"] for q in items],
        "agent_config": {k: v for k, v in cfg.items() if k != "system_prompt_text"},
        "system_prompt_sha256": hashlib.sha256(cfg["system_prompt_text"].encode()).hexdigest(),
        "models_served": sorted({m for ms in scores.models_served for m in ms}),
        "run_order_seed": args.seed, "concurrency": args.concurrency,
        "packages": {p: version(p) for p in ("anthropic", "mcp", "pandas")},
    }
    (resdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    a = summary["answerable"]
    print(json.dumps({"answerable_accuracy": a["accuracy_mean_over_questions"],
                      "ci95": a["accuracy_ci95_bootstrap_questions"],
                      "decline": summary["unanswerable"],
                      "grounding": summary["grounding"]["runs_with_any_unsupported_number"],
                      "cost": summary.get("estimated_cost_usd")
                      or summary.get("list_price_equivalent_usd")}, indent=2))


if __name__ == "__main__":
    main()
