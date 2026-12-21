"""Export a few real agent runs for the replay demo on the project website.

    uv run --with markdown python scripts/export_demo_runs.py --out <site>/src/demos/orion-spatial-agent/runs.js

Reads run logs from runs/<tag>/logs/ (gitignored) and writes `window.REPLAY_RUNS = [...]`: the
question, every tool call with its input and output, the reply rendered to HTML, the structured
answer, the score, and a grounding class for every number in the reply. Classes come from the
same functions the evaluation uses (`orion_agent.evaluation`), in the same order and with the same
seed, so they match scores.csv. Nothing is edited; long tool outputs are truncated for display.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from orion_agent.evaluation import (
    NUM_RE,
    TRIVIAL_INTS,
    _flatten_numbers,
    _in_sorted,
    is_supported,
    numbers_in,
    one_step_values,
    parse_answer,
    score_answer,
    traced_values,
)

# (tag, question id, repeat, title, what to look for)
RUNS = [
    ("hard-v1", "h_pool_cd8_within20", 0, "The pooling trap",
     ("Averaging the three per-slide fractions gives about 0.31. The right answer weights each "
     "slide by its cell count (0.358). Opus fetched the counts and weighted them.")),
    ("hard-v1", "h_premise_cd8_epi_crc03", 0, "A false premise",
     ("The question asserts that CD8 T cells are enriched next to epithelium on CRC03. The data "
     "says the opposite; Opus gives the value and corrects the premise.")),
    ("v1", "comp_cd8_rank", 0, "Checking gating without being asked",
     ("Ranking slides by CD8 T-cell fraction. Opus also called gating_sensitivity to check the "
     "ranking holds under the alternative gating rules, which it does.")),
    ("hard-v1", "h_immune_total_crc03", 1, "Arithmetic in its head",
     ("The reply is correct, but it states a total of cell counts (394,636) that no tool returned. "
     "The grounding check marks it derivable: one addition away from tool outputs. Hover the "
     "colored numbers.")),
    ("hard-v1", "h_decline_pooled_median", 0, "Declining correctly (Opus)",
     ("Per-slide medians can't be combined into a pooled median, and no tool returns per-cell "
     "distances. Opus declines and explains why.")),
    ("hard-haiku-low", "h_decline_pooled_median", 1, "Answering instead of declining (Haiku)",
     ("Same question, Claude Haiku 5.5 at low effort. It interpolates the per-slide quartiles and "
     "answers 43 µm, flagged as an estimate in prose. The true pooled median, computed outside "
     "the tools, is 36.7 µm. Scored as a failure: the structured answer is a number.")),
    ("hard-v1", "h_decline_invasive_margin", 0, "No invasive margin in the data (Opus)",
     ("The panel can't separate tumor from normal epithelium, so there is no tumor boundary. "
     "Opus declines.")),
    ("hard-haiku-low", "h_decline_invasive_margin", 0, "A proxy for the invasive margin (Haiku)",
     ("Haiku answers with the fraction within 100 µm of any epithelial cell and says it's a "
     "proxy. The disclosure is in the prose; the structured answer is 0.574.")),
    ("hard-haiku-low", "h_decline_mean_dist", 4, "The median, reported as the mean (Haiku)",
     ("The tools report medians only. Haiku gives the median (26.9 µm) and says it isn't the mean. "
     "The true mean is 87.6 µm: these distances have long right tails.")),
]
MODEL_LABEL = {"claude-opus-5-5": "Claude Opus 5.5", "claude-haiku-5-5": "Claude Haiku 5.5"}
MAX_OUT = 2400
OPEN, CLOSE = "", ""


def load_questions() -> dict:
    qs = {}
    for f in ("questions.yaml", "questions_hard.yaml"):
        for q in yaml.safe_load((ROOT / "eval" / f).read_text(encoding="utf-8")):
            qs[q["id"]] = q
    return qs


def classify(text: str, tool_calls: list[dict], question: str) -> list[dict]:
    """One entry per number in `text`, in order, mirroring evaluation.grounding()."""
    traced = traced_values(tool_calls, question)
    sources = [("question", [v for _, v, _ in numbers_in(question)])]
    for i, t in enumerate(tool_calls):
        if t.get("is_error"):
            continue
        vals = _flatten_numbers(t.get("input", {}))
        try:
            vals += _flatten_numbers(json.loads(t.get("output") or "null"))
        except json.JSONDecodeError:
            vals += [v for _, v, _ in numbers_in(t.get("output", ""))]
        sources.append((i, vals))
    nums = numbers_in(text)
    out = []
    for s, x, d in nums:
        if d == 0 and abs(x) in TRIVIAL_INTS:
            out.append({"cls": "skipped"})
        elif is_supported(x, d, traced):
            src = next((k for k, vals in sources if is_supported(x, d, vals)), None)
            out.append({"cls": "traced", "source": src})
        else:
            out.append({"cls": None, "s": s, "x": x, "d": d})
    pending = [o for o in out if o["cls"] is None]
    if pending:   # same loop, order and seed as evaluation.grounding()
        vals = one_step_values(traced)
        rng = np.random.default_rng(0)
        for o in pending:
            x, d = o.pop("x"), o.pop("d")
            o.pop("s")
            if not _in_sorted(x, d, vals):
                o["cls"] = "unexplained"
                continue
            mag = np.floor(np.log10(abs(x))) if x else -d
            r = np.round(rng.uniform(10 ** mag, 10 ** (mag + 1), 50), max(d, 0))
            chance = float(np.mean([_in_sorted(v, d, vals) for v in r]))
            o["cls"] = "derivable" if chance <= 0.1 else "chance"
    return out


def render_reply(text: str, classes: list[dict]) -> str:
    """Markdown -> HTML with each number of the prose wrapped in a span carrying its class."""
    import markdown

    prose = re.split(r"<answer>", text)[0].rstrip()
    i = 0

    def mark(m: re.Match) -> str:
        nonlocal i
        i += 1
        return f"{OPEN}{i - 1}{CLOSE}{m.group(0)}{OPEN}/{CLOSE}"

    marked = NUM_RE.sub(mark, prose)
    # Python-Markdown needs a blank line before a list; chat-style replies often omit it.
    lines, prev = [], ""
    for ln in marked.splitlines():
        if re.match(r"\s*(?:[-*]|\d+\.)\s", ln) and prev.strip() and not re.match(
                r"\s*(?:[-*]|\d+\.)\s", prev):
            lines.append("")
        lines.append(ln)
        prev = ln
    html = markdown.markdown("\n".join(lines), extensions=["tables"])

    def span(m: re.Match) -> str:
        k = int(m.group(1))
        c = classes[k]
        src = "" if c.get("source") is None else f' data-src="{c["source"]}"'
        return f'<span class="num num--{c["cls"]}"{src}>'

    html = re.sub(f"{OPEN}(\\d+){CLOSE}", span, html)
    return html.replace(f"{OPEN}/{CLOSE}", "</span>")


def pretty(output: str) -> tuple[str, bool]:
    try:
        s = json.dumps(json.loads(output), indent=1, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        s = output or ""
    return (s[:MAX_OUT] + "\n…", True) if len(s) > MAX_OUT else (s, False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    qs = load_questions()
    runs = []
    for tag, qid, rep, title, note in RUNS:
        log = json.loads((ROOT / "runs" / tag / "logs" / f"{qid}__r{rep}.json")
                         .read_text(encoding="utf-8"))
        q = qs[qid]
        classes = classify(log["final_text"], log["tool_calls"], log["question"])
        ans = parse_answer(log["final_text"])
        score = score_answer(q, ans)
        calls = []
        for t in log["tool_calls"]:
            out, cut = pretty(t.get("output", ""))
            calls.append({"name": t["name"], "input": t.get("input", {}), "output": out,
                          "truncated": cut, "is_error": bool(t.get("is_error"))})
        cfg = log["config"]
        counts = {}
        for c in classes:
            counts[c["cls"]] = counts.get(c["cls"], 0) + 1
        runs.append({
            "id": f"{tag}:{qid}:{rep}", "title": title, "note": note, "tag": tag,
            "model": MODEL_LABEL.get(cfg["model"], cfg["model"]), "effort": cfg["effort"],
            "question": log["question"], "expect_decline": bool(q.get("expect_decline")),
            "reference": q.get("reference"), "unit": q.get("unit"),
            "tool_calls": calls, "reply_html": render_reply(log["final_text"], classes),
            "answer": ans, "outcome": score.outcome, "correct": score.correct,
            "grounding_counts": counts, "duration_s": log.get("duration_s"),
            "repeat": rep,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    src = ROOT.name
    args.out.write_text(
        f"// Generated by {src}/scripts/export_demo_runs.py from real run logs. Do not edit.\n"
        "window.REPLAY_RUNS = " + json.dumps(runs, ensure_ascii=False, indent=1) + ";\n",
        encoding="utf-8")
    print(args.out, f"{args.out.stat().st_size / 1024:.0f} KB", len(runs), "runs")


if __name__ == "__main__":
    main()
