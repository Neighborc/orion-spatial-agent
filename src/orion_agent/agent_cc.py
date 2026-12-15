"""Claude Code headless runtime: answer one question with `claude -p` and the MCP server.

This runs on the signed-in Claude Code account (e.g. a Max plan) instead of API credits. The
session is isolated so the agent sees only the analysis tools:
- `--tools ""`: no built-in tools (no shell, file reading or web), so it can't read the result
  files directly;
- `--strict-mcp-config --mcp-config`: only the Orion MCP server, and `--allowedTools mcp__orion`
  so its tools run without permission prompts;
- `--setting-sources ""`: no user/project settings, so no global or project CLAUDE.md, hooks or
  permission rules; `--disable-slash-commands`: no skills; `--no-session-persistence`;
- `--system-prompt`: replaces Claude Code's default system prompt with ours;
- the working directory is an empty temporary folder, and ANTHROPIC_API_KEY is removed from the
  child's environment, so the run can't fall back to API billing.
Claude Code still adds its own harness context (environment details, safety rules, account
context); that is a difference from the SDK runtime and is recorded in DESIGN.md.

`--output-format stream-json` gives every assistant message (with usage and the model that served
it), every tool call and every tool result, which `parse_stream` turns into the same `RunLog` the
SDK runtime produces, so scoring and grounding are identical for both runtimes.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import time
import uuid

from orion_agent.agent import RunLog
from orion_agent.config import REPO_ROOT

SERVER_NAME = "orion"
PREFIX = f"mcp__{SERVER_NAME}__"


def mcp_config(python: str) -> str:
    return json.dumps({"mcpServers": {SERVER_NAME: {
        "command": python, "args": ["-m", "orion_agent.mcp_server"], "cwd": str(REPO_ROOT)}}})


def build_command(question: str, cfg: dict, python: str) -> list[str]:
    exe = shutil.which(cfg.get("claude_cli", "claude")) or cfg.get("claude_cli", "claude")
    return [exe, "-p", question, "--output-format", "stream-json", "--verbose",
            "--model", cfg["model"], "--effort", cfg["effort"],
            "--max-turns", str(cfg["max_tool_rounds"]),
            "--system-prompt", cfg["system_prompt_text"],
            "--tools", "", "--strict-mcp-config", "--mcp-config", mcp_config(python),
            "--allowedTools", f"mcp__{SERVER_NAME}", "--setting-sources", "",
            "--disable-slash-commands", "--no-session-persistence"]


def _tool_output(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content or [] if isinstance(c, dict))


def parse_stream(lines: list[str], log: RunLog) -> RunLog:
    """Fill `log` from Claude Code's stream-json events."""
    calls: dict[str, dict] = {}         # assistant message id -> api-call record
    tools: dict[str, dict] = {}         # tool_use id -> tool-call record
    order: list[str] = []
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        e = json.loads(line)
        kind = e.get("type")
        if kind == "system" and e.get("subtype") == "init":
            log.config["claude_code"] = {
                "version": e.get("claude_code_version"), "model": e.get("model"),
                "tools": e.get("tools"), "mcp_servers": e.get("mcp_servers"),
                "api_key_source": e.get("apiKeySource"), "permission_mode":
                e.get("permissionMode")}
            servers = {s.get("name"): s.get("status") for s in e.get("mcp_servers") or []}
            if servers.get(SERVER_NAME) != "connected":
                log.stop, log.error = "error", f"MCP server not connected: {servers}"
        elif kind == "assistant":
            m = e.get("message", {})
            rec = calls.setdefault(m.get("id") or uuid.uuid4().hex, {
                "round": len(calls), "request_id": m.get("id"), "model": m.get("model"),
                "stop_reason": None, "fallback": False, "n_thinking_blocks": 0})
            u = m.get("usage") or {}
            rec["usage"] = {k: u.get(k) for k in ("input_tokens", "output_tokens",
                                                  "cache_read_input_tokens",
                                                  "cache_creation_input_tokens")}
            rec["stop_reason"] = m.get("stop_reason") or rec["stop_reason"]
            rec["fallback"] = m.get("model") not in (None, log.model_requested)
            for b in m.get("content") or []:
                if b.get("type") == "thinking":
                    rec["n_thinking_blocks"] += 1
                elif b.get("type") == "tool_use":
                    name = b.get("name", "")
                    tools[b["id"]] = {"round": rec["round"], "id": b["id"],
                                      "name": name.removeprefix(PREFIX), "input": b.get("input"),
                                      "output": "", "is_error": None, "latency_s": None}
                    order.append(b["id"])
        elif kind == "user":
            for b in (e.get("message") or {}).get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    t = tools.get(b.get("tool_use_id"))
                    if t is not None:
                        t["output"] = _tool_output(b.get("content"))
                        t["is_error"] = bool(b.get("is_error"))
        elif kind == "result":
            log.final_text = e.get("result") or ""
            sub = e.get("subtype")
            if log.stop != "error":
                log.stop = ("end_turn" if sub == "success" and not e.get("is_error")
                            else "max_tool_rounds" if sub == "error_max_turns"
                            else e.get("stop_reason") or sub or "error")
            log.config["claude_code_result"] = {
                "num_turns": e.get("num_turns"), "duration_api_ms": e.get("duration_api_ms"),
                # what the same tokens would cost at API list prices; not billed on a plan
                "list_price_equivalent_usd": e.get("total_cost_usd")}
    log.api_calls = list(calls.values())
    log.tool_calls = [tools[i] for i in order]
    if not log.stop:
        log.stop, log.error = "error", log.error or "no result event"
    return log


async def run_agent_claude_code(question: str, cfg: dict, timeout_s: float = 900) -> RunLog:
    import sys

    log = RunLog(run_id=uuid.uuid4().hex[:12], question=question,
                 model_requested=cfg["model"],
                 config={k: v for k, v in cfg.items() if k != "system_prompt_text"},
                 started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    env = {k: v for k, v in os.environ.items()
           if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="orion-agent-") as cwd:
        try:
            proc = await asyncio.create_subprocess_exec(
                *build_command(question, cfg, sys.executable), cwd=cwd, env=env,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
            parse_stream(out.decode("utf-8", "replace").splitlines(), log)
            if proc.returncode and log.stop != "end_turn":
                log.error = (log.error or "") + f" exit {proc.returncode}: " \
                    + err.decode("utf-8", "replace")[-500:]
        except TimeoutError:
            proc.kill()
            log.stop, log.error = "error", f"timeout after {timeout_s}s"
        except OSError as e:
            log.stop, log.error = "error", f"cannot start claude CLI: {e}"
    log.duration_s = round(time.perf_counter() - t0, 2)
    return log

