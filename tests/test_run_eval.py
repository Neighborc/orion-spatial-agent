"""End to end: eval/run_eval.py with a scripted fake model, the real MCP server over synthetic
data, and a two-question set. Checks resumable logging, scoring and the summary. No network."""

from __future__ import annotations

import importlib.util
import json
import sys

import yaml

from orion_agent import agent as agent_mod
from orion_agent import mcp_server
from tests.test_agent import FakeModel, response, text, tool_use
from tests.test_tools import make_data

QUESTIONS = [
    {"id": "frac", "text": "CD8 near epithelium in S1?", "format": "number",
     "category": "infiltration", "answer_type": "number", "reference": 0.5, "unit": "fraction",
     "tolerance": {"abs": 0.001}, "gating": "sensitive"},
    {"id": "treg", "text": "Treg fraction?", "format": "number", "category": "unanswerable",
     "answer_type": "number", "reference": None, "expect_decline": True,
     "gating": "not_applicable"},
]


def load_run_eval():
    spec = importlib.util.spec_from_file_location("run_eval", "eval/run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_eval_end_to_end(tmp_path, monkeypatch):
    from orion_agent.tools import Tools

    tools = Tools(make_data())
    monkeypatch.setattr(mcp_server, "_tools", lambda: tools)
    qfile = tmp_path / "questions.yaml"
    qfile.write_text(yaml.safe_dump(QUESTIONS), encoding="utf-8")
    run_eval = load_run_eval()
    monkeypatch.setattr(run_eval, "REPO_ROOT", tmp_path)

    calls = {"n": 0}

    async def fake_run_agent(question, cfg):
        calls["n"] += 1
        if "Treg" in question:
            script = [response("end_turn", text('No Treg class. <answer>{"declined": true, '
                                                '"reason": "no Treg class"}</answer>'))]
        else:  # first repeat grounded, second invents a number
            extra = "" if calls["n"] % 2 else " Roughly 61% overall."
            script = [response("tool_use", tool_use(1, "distance_to_epithelium",
                                                    {"slide": "S1", "cell_type": "CD8 T cell"})),
                      response("end_turn", text("Half are within 20 µm." + extra +
                                                ' <answer>{"declined": false, "value": 0.5}'
                                                "</answer>"))]
        return await agent_mod.run_agent(question, cfg, FakeModel(script),
                                         mcp_server=mcp_server.server)

    monkeypatch.setattr(run_eval, "run_agent", fake_run_agent)
    argv = ["run_eval.py", "--tag", "t", "--k", "2", "--questions", str(qfile)]
    monkeypatch.setattr(sys, "argv", argv)
    run_eval.main()
    assert calls["n"] == 4
    run_eval.main()                      # resumes: every run already logged
    assert calls["n"] == 4

    res = tmp_path / "eval" / "results" / "agent" / "t"
    summary = json.loads((res / "summary.json").read_text())
    assert summary["n_runs"] == 4
    assert summary["answerable"]["accuracy_mean_over_questions"] == 1.0
    assert summary["unanswerable"]["correct_decline_rate_mean_over_questions"] == 1.0
    assert summary["grounding"]["unsupported_numbers"] == 1
    assert summary["grounding"]["runs_with_any_unsupported_number"] == 0.25
    manifest = json.loads((res / "manifest.json").read_text())
    assert manifest["models_served"] == ["claude-opus-5-5"] and manifest["k"] == 2
