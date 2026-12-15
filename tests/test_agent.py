"""The agent loop, with a scripted fake model and the real MCP server (in-process) over
synthetic data. No network."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from orion_agent import mcp_server
from orion_agent.agent import load_agent_config, run_agent
from orion_agent.tools import Tools
from tests.test_tools import make_data


@pytest.fixture(autouse=True)
def synthetic_server(monkeypatch):
    tools = Tools(make_data())
    monkeypatch.setattr(mcp_server, "_tools", lambda: tools)


def tool_use(i, name, args):
    return NS(type="tool_use", id=f"tu{i}", name=name, input=args)


def text(t):
    return NS(type="text", text=t)


def response(stop, *blocks, model="claude-opus-5-5"):
    return NS(stop_reason=stop, content=list(blocks), model=model,
              usage=NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=0,
                       cache_creation_input_tokens=0, iterations=None), _request_id="req")


class FakeModel:
    def __init__(self, script):
        self.script, self.requests = list(script), []

    async def __call__(self, **kw):
        # Record what the model would see (a copy: the loop keeps appending to messages).
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self.script.pop(0)


def cfg(**over):
    return {**load_agent_config(), **over}


def run(model, **over):
    return asyncio.run(run_agent("CD8 T cells near epithelium in S1?", cfg(**over), model,
                                 mcp_server=mcp_server.server))


def test_loop_runs_tools_logs_everything_and_returns_final_text():
    model = FakeModel([
        response("tool_use", text("Looking it up."),
                 tool_use(1, "distance_to_epithelium", {"slide": "S1", "cell_type": "CD8 T cell"}),
                 tool_use(2, "distance_to_epithelium", {"slide": "S9", "cell_type": "CD8 T cell"})),
        response("end_turn", text('Half. <answer>{"declined": false, "value": 0.5}</answer>')),
    ])
    log = run(model)
    assert log.stop == "end_turn" and log.final_text.endswith("</answer>")
    assert [t["is_error"] for t in log.tool_calls] == [False, True]
    assert '"fraction_within":0.5' in log.tool_calls[0]["output"]
    assert "loaded slides" in log.tool_calls[1]["output"]
    # both results went back in ONE user message, in order, with ids matching the calls
    sent = model.requests[1]["messages"][-1]
    assert sent["role"] == "user" and [r["tool_use_id"] for r in sent["content"]] == ["tu1", "tu2"]
    assert sent["content"][1]["is_error"] is True
    # tool definitions come from the MCP listing, sorted, with schemas
    names = [t["name"] for t in model.requests[0]["tools"]]
    assert names == sorted(names) and "calculate" in names
    d = log.to_dict()
    assert d["usage"]["input_tokens"] == 200 and d["models_served"] == ["claude-opus-5-5"]
    assert d["fallback_used"] is False


def test_round_limit_and_refusal_and_fallback_are_recorded():
    loop = [response("tool_use", tool_use(i, "dataset_info", {})) for i in range(3)]
    assert run(FakeModel(loop), max_tool_rounds=3).stop == "max_tool_rounds"
    log = run(FakeModel([response("refusal", text(""))]))
    assert log.stop == "refusal" and log.final_text == ""
    fb = response("end_turn", NS(type="fallback"), text("x"), model="claude-opus-4-8")
    d = run(FakeModel([fb])).to_dict()
    assert d["fallback_used"] and d["models_served"] == ["claude-opus-4-8"]


def test_api_error_is_logged_not_raised():
    async def boom(**kw):
        raise RuntimeError("network down")
    log = run(boom)
    assert log.stop == "error" and "network down" in log.error
