"""Claude Code runtime: command isolation flags and stream-json parsing (no CLI calls)."""

from __future__ import annotations

import asyncio
import json

from orion_agent import agent_cc
from orion_agent.agent import RunLog, load_agent_config
from orion_agent.evaluation import score_run


def new_log() -> RunLog:
    return RunLog(run_id="r", question="q?", model_requested="claude-opus-5-5", config={},
                  started="t")


def test_command_isolates_the_session():
    cfg = load_agent_config()
    cmd = agent_cc.build_command("Q?", cfg, "py")
    flag = {a: cmd[i + 1] for i, a in enumerate(cmd[:-1]) if a.startswith("--")}
    assert flag["--tools"] == "" and flag["--setting-sources"] == ""
    assert "--strict-mcp-config" in cmd and "--disable-slash-commands" in cmd
    assert flag["--allowedTools"] == "mcp__orion"
    assert flag["--system-prompt"] == cfg["system_prompt_text"]
    assert flag["--model"] == cfg["model"] and flag["--effort"] == cfg["effort"]
    servers = json.loads(flag["--mcp-config"])["mcpServers"]
    assert list(servers) == ["orion"] and servers["orion"]["args"][-1] == "orion_agent.mcp_server"


def ev(**kw) -> str:
    return json.dumps(kw)


def msg(mid, *content, model="claude-opus-5-5", out=10):
    return ev(type="assistant", message={"id": mid, "model": model, "stop_reason": None,
                                         "content": list(content),
                                         "usage": {"input_tokens": 2, "output_tokens": out,
                                                   "cache_read_input_tokens": 100,
                                                   "cache_creation_input_tokens": 50}})


INIT = ev(type="system", subtype="init", model="claude-opus-5-5", apiKeySource="none",
          tools=["mcp__orion__distance_to_epithelium"],
          mcp_servers=[{"name": "orion", "status": "connected"}])
OUT = '{"median_um":26.9,"within_um":20.0,"fraction_within":0.4214}'
STREAM = [
    INIT,
    msg("m1", {"type": "thinking", "thinking": ""}),
    msg("m1", {"type": "tool_use", "id": "t1", "name": "mcp__orion__distance_to_epithelium",
               "input": {"slide": "CRC01", "cell_type": "CD8 T cell"}}, out=30),
    ev(type="user", message={"content": [{"type": "tool_result", "tool_use_id": "t1",
                                          "content": [{"type": "text", "text": OUT}]}]}),
    msg("m2", {"type": "text", "text": "42.14% are within 20 µm."}),
    ev(type="result", subtype="success", is_error=False, num_turns=2, total_cost_usd=0.05,
       result='42.14% are within 20 µm. <answer>{"declined": false, "value": 0.4214}</answer>'),
]


def test_parse_stream_builds_the_same_runlog_as_the_sdk_runtime():
    log = agent_cc.parse_stream(STREAM, new_log())
    assert log.stop == "end_turn" and log.error is None
    assert [c["request_id"] for c in log.api_calls] == ["m1", "m2"]
    assert log.api_calls[0]["usage"]["output_tokens"] == 30       # last event of the message
    assert log.api_calls[0]["n_thinking_blocks"] == 1
    (t,) = log.tool_calls
    assert t["name"] == "distance_to_epithelium" and t["output"] == OUT and t["is_error"] is False
    d = log.to_dict()
    assert d["models_served"] == ["claude-opus-5-5"] and not d["fallback_used"]
    assert log.config["claude_code"]["api_key_source"] == "none"
    q = {"id": "q", "answer_type": "number", "reference": 0.4214, "unit": "fraction",
         "tolerance": {"abs": 0.001}, "category": "x", "gating": "robust"}
    s = score_run(q, d)
    assert s["outcome"] == "correct" and s["grounding_n_unsupported"] == 0
    assert s["list_price_usd"] == 0.05


def test_parse_stream_failures():
    down = INIT.replace('"connected"', '"failed"')
    log = agent_cc.parse_stream([down, STREAM[-1]], new_log())
    assert log.stop == "error" and "not connected" in log.error
    maxed = ev(type="result", subtype="error_max_turns", is_error=True, result="")
    assert agent_cc.parse_stream([INIT, maxed], new_log()).stop == "max_tool_rounds"
    assert agent_cc.parse_stream([INIT], new_log()).stop == "error"           # no result event
    other = msg("m1", {"type": "text", "text": "x"}, model="claude-opus-4-8")
    assert agent_cc.parse_stream([INIT, other, STREAM[-1]], new_log()).fallback_used


def test_missing_cli_is_a_logged_error(monkeypatch):
    cfg = {**load_agent_config(), "claude_cli": "definitely-not-a-real-cli-xyz"}
    log = asyncio.run(agent_cc.run_agent_claude_code("q?", cfg))
    assert log.stop == "error" and "cannot start" in log.error
