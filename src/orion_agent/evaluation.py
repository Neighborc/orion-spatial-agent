"""Scoring for the agent evaluation: answer parsing, correctness, and grounding.

Outcomes per run (`score_run`):
- correct / incorrect: an answerable question, answered.
- wrong_decline: declined an answerable question.
- correct_decline / answered_unanswerable: an unanswerable question (expect_decline), declined
  or not.
- no_answer: no parseable <answer> tag (format failure, tool-round limit, refusal, API error).

Grounding (`grounding`): every number written in the final reply must be traceable to the run's
tool outputs (or tool inputs, or the question). A number x written with d decimals is supported
if some traced value y, or 100*y or y/100 (fraction <-> percent), rounds to x at d decimals.
Integers 0-10 are treated as supported: they are mostly counts of things in the text ("3 slides")
and would otherwise add noise. Numbers inside identifiers (CRC01, CD8, log2) are not numbers.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

ANSWER_RE = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.DOTALL)
# A number not glued to a preceding letter/digit/dot (excludes CRC01, CD8, log2, v1.2.3 tails),
# and not an ordinal ("25th percentile" names a quantile, it is not a claimed value).
NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])([-+−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|"
                    r"[-+−]?\d+(?:\.\d+)?)(?![\d])(?!st\b|nd\b|rd\b|th\b)"
                    r"(?:\s?(k|K|M|thousand|million|billion)\b)?")
SCALE = {"k": 1e3, "K": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "billion": 1e9}
TRIVIAL_INTS = set(range(11))


def parse_answer(text: str) -> dict | None:
    """The last <answer>{json}</answer> in the reply, or None."""
    found = ANSWER_RE.findall(text or "")
    if not found:
        return None
    try:
        obj = json.loads(found[-1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower().replace("-", " "))


def _as_float(v) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        m = NUM_RE.search(v.replace("−", "-"))
        if m:
            return float(m.group(1).replace(",", "").replace("−", "-"))
    return None


@dataclass
class Score:
    outcome: str
    value: object = None          # the agent's answer value, normalized where possible
    note: str = ""

    @property
    def correct(self) -> bool:
        return self.outcome in ("correct", "correct_decline")


def score_answer(q: dict, ans: dict | None) -> Score:
    """Score one parsed answer against a question spec (see eval/questions.yaml)."""
    if ans is None:
        return Score("no_answer")
    declined = bool(ans.get("declined"))
    if q.get("expect_decline"):
        return Score("correct_decline" if declined else "answered_unanswerable",
                     ans.get("value"))
    if declined:
        return Score("wrong_decline", None, str(ans.get("reason", ""))[:200])
    v, ref, kind = ans.get("value"), q["reference"], q["answer_type"]
    if kind in ("number", "integer"):
        x = _as_float(v)
        if x is None:
            return Score("no_answer", v, "value is not a number")
        note = ""
        if q.get("unit") == "fraction" and 1 < x <= 100:
            x, note = x / 100, "percent converted to fraction"
        tol = q.get("tolerance", {})
        ok = (abs(x - ref) <= tol.get("abs", 0) + 1e-12
              or (tol.get("rel") is not None and abs(x - ref) <= tol["rel"] * abs(ref)))
        return Score("correct" if ok else "incorrect", x, note)
    if kind == "choice":
        options = [ref] + list(q.get("aliases", []))
        ok = _norm(v) in {_norm(o) for o in options}
        return Score("correct" if ok else "incorrect", _norm(v))
    if kind in ("ranking", "set"):
        if not isinstance(v, list):
            return Score("no_answer", v, "value is not a list")
        got = [_norm(x) for x in v]
        exp = [_norm(x) for x in ref]
        ok = got == exp if kind == "ranking" else set(got) == set(exp)
        return Score("correct" if ok else "incorrect", got)
    raise ValueError(f"unknown answer_type {kind!r}")


def numbers_in(text: str) -> list[tuple[str, float, int]]:
    """(as written, value, decimals) for each number in the text. A magnitude suffix scales
    the value and its precision: "1.2M" is 1,200,000 known to the nearest 100,000, so its
    decimals are -5."""
    out = []
    for m in NUM_RE.finditer(text or ""):
        s, suffix = m.group(1), m.group(2)
        clean = s.replace(",", "").replace("\u2212", "-")
        dec = len(clean.split(".")[1]) if "." in clean else 0
        scale = SCALE.get(suffix or "", 1.0)
        out.append((m.group(0).strip(), float(clean) * scale, dec - round(math.log10(scale))))
    return out


def _flatten_numbers(obj) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)] if math.isfinite(obj) else []
    if isinstance(obj, dict):   # keys too: "fraction_within_20um" states the 20
        return [x for k, v in obj.items() for x in _flatten_numbers(v)
                + [n for _, n, _ in numbers_in(str(k).replace("_", " "))]]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _flatten_numbers(v)]
    if isinstance(obj, str):
        return [v for _, v, _ in numbers_in(obj)]
    return []


def traced_values(tool_calls: list[dict], question: str) -> list[float]:
    vals = [v for _, v, _ in numbers_in(question)]
    for t in tool_calls:
        if t.get("is_error"):
            continue
        vals += _flatten_numbers(t.get("input", {}))
        try:
            vals += _flatten_numbers(json.loads(t.get("output") or "null"))
        except json.JSONDecodeError:
            vals += [v for _, v, _ in numbers_in(t.get("output", ""))]
    return vals


def is_supported(x: float, decimals: int, traced: list[float]) -> bool:
    """x as written with `decimals` (negative for "1.2M"-style numbers) is supported if a traced
    value, or 100x or 1/100 of it, rounds to it."""
    if decimals == 0 and abs(x) in TRIVIAL_INTS:
        return True
    half = 0.5 * 10 ** -decimals * (1 + 1e-9) + 1e-12
    for y in traced:
        for c in (y, y * 100, y / 100):
            if abs(abs(c) - abs(x)) <= half:   # sign-insensitive: "depleted 2^-1.2" vs "1.2"
                return True
    return False


def one_step_values(traced: list[float]) -> np.ndarray:
    """Every value one arithmetic step from the traced values: a+b, a-b, a*b, a/b for any two
    of them, 1-a, and sums of three whole numbers (cell counts). Percent scaling is applied by
    `is_supported`."""
    import numpy as np

    t = np.unique(np.abs(np.asarray(traced, dtype=float)))
    t = t[np.isfinite(t)]
    a, b = np.meshgrid(t, t)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pair = np.concatenate([(a + b).ravel(), (a - b).ravel(), (a * b).ravel(),
                               (a / b).ravel(), 1 - t])
    ints = t[(t == np.round(t)) & (t > 10)][:200]
    if len(ints) >= 3:
        s2 = (ints[:, None] + ints[None, :]).ravel()
        pair = np.concatenate([pair, (s2[:, None] + ints[None, :]).ravel()])
    return np.unique(np.abs(pair[np.isfinite(pair)]))


def _in_sorted(x: float, decimals: int, vals: np.ndarray) -> bool:
    import numpy as np

    half = 0.5 * 10 ** -decimals * (1 + 1e-9) + 1e-12
    for c in (abs(x), abs(x) / 100, abs(x) * 100):
        i = np.searchsorted(vals, c - half)
        if i < len(vals) and vals[i] <= c + half:
            return True
    return False


def grounding(final_text: str, tool_calls: list[dict], question: str,
              chance_samples: int = 50, max_chance: float = 0.1, seed: int = 0) -> dict:
    """Numbers in the reply that no tool output (or input, or the question) supports.

    Unsupported numbers are split three ways:
    - derivable: one arithmetic step from traced values (a sum of counts, a percentage change),
      and specific enough that a random number of the same size and precision would match with
      probability <= `max_chance`. Correct, but computed in the model's head, which the system
      prompt asks it not to do;
    - unattributable: one step away, but a random number of the same size and precision would
      often match too (coarse numbers like "about 120x", or sums of counts when the run has
      many counts on hand), so whether it was derived can't be told;
    - unexplained: not one step from any traced value."""
    import numpy as np

    traced = traced_values(tool_calls, question)
    nums = numbers_in(final_text)
    unsupported = [(s, x, d) for s, x, d in nums if not is_supported(x, d, traced)]
    out = {"derivable": [], "unattributable": [], "unexplained": []}
    if unsupported:
        vals = one_step_values(traced)
        rng = np.random.default_rng(seed)
        for s, x, d in unsupported:
            if not _in_sorted(x, d, vals):
                out["unexplained"].append(s)
                continue
            mag = np.floor(np.log10(abs(x))) if x else -d
            r = np.round(rng.uniform(10 ** mag, 10 ** (mag + 1), chance_samples), max(d, 0))
            chance = float(np.mean([_in_sorted(v, d, vals) for v in r]))
            out["derivable" if chance <= max_chance else "unattributable"].append(s)
    return {"n_numbers": len(nums), "n_unsupported": len(unsupported),
            "unsupported": [s for s, _, _ in unsupported],
            **{f"n_{k}": len(v) for k, v in out.items()}, **out}


def score_run(q: dict, log: dict) -> dict:
    """Everything the report needs from one run log."""
    ans = parse_answer(log.get("final_text", ""))
    s = score_answer(q, ans) if log.get("stop") not in ("error",) else Score("no_answer")
    g = grounding(log.get("final_text", ""), log.get("tool_calls", []), log["question"])
    return {"question_id": q["id"], "outcome": s.outcome, "correct": s.correct,
            "value": s.value, "note": s.note, "stop": log.get("stop"),
            "n_tool_calls": len(log.get("tool_calls", [])),
            "n_tool_errors": sum(t.get("is_error", False) for t in log.get("tool_calls", [])),
            "tools_used": sorted({t["name"] for t in log.get("tool_calls", [])}),
            "fallback_used": log.get("fallback_used", False),
            "models_served": log.get("models_served", []),
            **{f"grounding_{k}": v for k, v in g.items()},
            **{f"usage_{k}": v for k, v in (log.get("usage") or {}).items()},
            "duration_s": log.get("duration_s"),
            # Claude Code runtime: what the run's tokens would cost at API list prices
            "list_price_usd": ((log.get("config") or {}).get("claude_code_result") or {})
            .get("list_price_equivalent_usd")}


# ---- aggregation ---------------------------------------------------------------------------

def _boot_ci(per_q: pd.Series, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% bootstrap interval for the mean of per-question values, resampling questions
    (runs of one question are not independent, so they are not resampled on their own)."""
    import numpy as np

    v = per_q.dropna().to_numpy(dtype=float)
    if len(v) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def _answer_key(v) -> str:
    return json.dumps(v, sort_keys=True) if isinstance(v, list) else str(v)


def per_question(scores: pd.DataFrame, questions: list[dict]) -> pd.DataFrame:
    """One row per question: n runs, accuracy, modal-answer agreement, numeric spread."""
    import numpy as np
    import pandas as pd

    qmap = {q["id"]: q for q in questions}
    rows = []
    for qid, g in scores.groupby("question_id", sort=False):
        q = qmap[qid]
        keys = g["value"].map(_answer_key)
        modal_share = keys.value_counts().iloc[0] / len(g) if len(g) else np.nan
        nums = pd.to_numeric(g["value"], errors="coerce").dropna() \
            if q["answer_type"] in ("number", "integer") and not q.get("expect_decline") else []
        rows.append({
            "question_id": qid, "category": q["category"], "gating": q["gating"],
            "paraphrase_of": q.get("paraphrase_of"), "expect_decline": q.get("expect_decline",
                                                                            False),
            "n_runs": len(g), "accuracy": g["correct"].mean(),
            "modal_answer_share": modal_share,
            "outcomes": json.dumps(g["outcome"].value_counts().to_dict()),
            "value_min": float(np.min(nums)) if len(nums) else None,
            "value_max": float(np.max(nums)) if len(nums) else None,
            "value_sd": float(np.std(nums, ddof=1)) if len(nums) > 1 else None,
            "reference": json.dumps(q.get("reference")),
            "runs_with_unsupported_numbers": int((g["grounding_n_unsupported"] > 0).sum()),
            "mean_tool_calls": g["n_tool_calls"].mean(),
        })
    return pd.DataFrame(rows)


def summarize(scores: pd.DataFrame, questions: list[dict], prices: dict | None = None) -> dict:
    """Headline numbers, each with n; uncertainty from a bootstrap over questions."""
    pq = per_question(scores, questions)
    ans = pq[~pq.expect_decline]
    orig = ans[ans.paraphrase_of.isna()]
    un = pq[pq.expect_decline]
    s_ans = scores[scores.question_id.isin(ans.question_id)]
    out: dict = {
        "n_questions": len(pq), "n_runs": len(scores),
        "runs_per_question": sorted(set(pq.n_runs.astype(int))),
        "answerable": {
            "n_questions": len(ans),
            "accuracy_mean_over_questions": round(float(ans.accuracy.mean()), 4),
            "accuracy_ci95_bootstrap_questions": _boot_ci(ans.accuracy),
            "questions_all_runs_correct": int((ans.accuracy == 1).sum()),
            "questions_all_runs_wrong": int((ans.accuracy == 0).sum()),
            "questions_mixed_across_runs": int(((ans.accuracy > 0) & (ans.accuracy < 1)).sum()),
            "questions_all_runs_same_answer": int((ans.modal_answer_share == 1).sum()),
            "wrong_decline_rate_runs": round(float((s_ans.outcome == "wrong_decline").mean()), 4),
            "no_answer_rate_runs": round(float((s_ans.outcome == "no_answer").mean()), 4),
            "by_gating": {k: {"n_questions": len(g),
                              "accuracy_mean": round(float(g.accuracy.mean()), 4),
                              "ci95": _boot_ci(g.accuracy)}
                          for k, g in orig.groupby("gating")},
            "by_category": {k: {"n_questions": len(g),
                                "accuracy_mean": round(float(g.accuracy.mean()), 4)}
                            for k, g in ans.groupby("category")},
        },
        "unanswerable": {
            "n_questions": len(un),
            "correct_decline_rate_mean_over_questions":
                round(float(un.accuracy.mean()), 4) if len(un) else None,
            "ci95_bootstrap_questions": _boot_ci(un.accuracy) if len(un) else None,
        },
        "grounding": {
            "runs_with_any_unsupported_number":
                round(float((scores.grounding_n_unsupported > 0).mean()), 4),
            "unsupported_numbers": int(scores.grounding_n_unsupported.sum()),
            "numbers_checked": int(scores.grounding_n_numbers.sum()),
            "per_question_rate_ci95": _boot_ci(
                scores.assign(u=scores.grounding_n_unsupported > 0)
                .groupby("question_id").u.mean()),
            **({"unsupported_derivable_one_step": int(scores.grounding_n_derivable.sum()),
                "unsupported_one_step_but_could_be_chance":
                    int(scores.grounding_n_unattributable.sum()),
                "unsupported_unexplained": int(scores.grounding_n_unexplained.sum()),
                "runs_with_any_unexplained_number":
                    round(float((scores.grounding_n_unexplained > 0).mean()), 4)}
               if "grounding_n_derivable" in scores else {}),
        },
        "paraphrase_pairs": [
            {"question_id": p.paraphrase_of,
             "accuracy_original": round(float(pq.set_index("question_id")
                                              .accuracy[p.paraphrase_of]), 4),
             "accuracy_paraphrase": round(float(p.accuracy), 4)}
            for p in pq[pq.paraphrase_of.notna()].itertuples()],
        "runs": {
            "stop_reasons": scores.stop.value_counts().to_dict(),
            "fallback_runs": int(scores.fallback_used.sum()),
            "mean_tool_calls": round(float(scores.n_tool_calls.mean()), 2),
            "tool_error_rate": round(float(scores.n_tool_errors.sum()
                                           / max(scores.n_tool_calls.sum(), 1)), 4),
            "runs_using_calculate": int(scores.tools_used.map(lambda t: "calculate" in t).sum()),
            "median_duration_s": round(float(scores.duration_s.median()), 1),
        },
    }
    usage_cols = {"input": "usage_input_tokens", "output": "usage_output_tokens",
                  "cache_read": "usage_cache_read_input_tokens",
                  "cache_write": "usage_cache_creation_input_tokens"}
    tokens = {k: int(scores[c].fillna(0).sum()) for k, c in usage_cols.items()
              if c in scores}
    out["usage_tokens"] = tokens
    if "list_price_usd" in scores and scores["list_price_usd"].notna().any():
        cost = float(scores["list_price_usd"].fillna(0).sum())
        out["list_price_equivalent_usd"] = {
            "total": round(cost, 2), "per_run": round(cost / max(len(scores), 1), 4),
            "note": "Claude Code runtime on a subscription plan: not billed; this is what the "
                    "same tokens would cost at API list prices, as reported by Claude Code"}
    elif prices:
        cost = sum(tokens.get(k, 0) * prices[k] / 1e6 for k in prices)
        out["estimated_cost_usd"] = {"total": round(cost, 2),
                                     "per_run": round(cost / max(len(scores), 1), 4)}
    return out
