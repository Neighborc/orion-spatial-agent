"""Answer one question with Claude and the MCP analysis tools, logging every step.

    uv run python -m orion_agent.agent "What fraction of cells in CRC02 are CD8 T cells?"

Two runtimes (config `runtime`): `claude_code` runs headless Claude Code on the signed-in plan
(see `agent_cc.py`); `sdk` is the Anthropic SDK loop in this file, billed to API credits. Both
produce the same `RunLog`.

The SDK loop is written out (not the SDK's tool runner) because the evaluation needs a complete,
ordered log: every API call (model that served it, usage, stop reason, request id) and every tool
call (input, full output text, error flag, latency). The grounding check in `evaluation.py`
matches the numbers in the final answer against the tool outputs recorded here.

The model call is injectable (`create`), so the loop is unit-tested with a scripted fake model
and the real MCP server, without network access.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from mcp import Client
from mcp.client.stdio import StdioServerParameters

from orion_agent.config import REPO_ROOT, repo_path

AGENT_CONFIG = REPO_ROOT / "configs" / "agent.yaml"


def load_agent_config(path: Path | str = AGENT_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg["system_prompt_text"] = repo_path(cfg["system_prompt"]).read_text(encoding="utf-8")
    return cfg


@dataclass
class RunLog:
    run_id: str
    question: str
    model_requested: str
    config: dict
    started: str
    api_calls: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    final_text: str = ""
    stop: str = ""            # end_turn | max_tool_rounds | refusal | max_tokens | error
    error: str | None = None
    duration_s: float = 0.0

    @property
    def models_served(self) -> list[str]:
        return sorted({c["model"] for c in self.api_calls if c.get("model")})

    @property
    def fallback_used(self) -> bool:
        return any(c.get("fallback") for c in self.api_calls)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["models_served"] = self.models_served
        d["fallback_used"] = self.fallback_used
        d["usage"] = {k: sum(c["usage"].get(k, 0) or 0 for c in self.api_calls)
                      for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                "cache_creation_input_tokens")}
        return d


def _usage(resp: Any) -> dict:
    u = getattr(resp, "usage", None)
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens",
            "cache_creation_input_tokens")
    return {k: getattr(u, k, None) for k in keys} if u is not None else {}


def _fallback(resp: Any) -> bool:
    if any(getattr(b, "type", None) == "fallback" for b in resp.content):
        return True
    iters = getattr(getattr(resp, "usage", None), "iterations", None) or []
    return any(getattr(i, "type", None) == "fallback_message" for i in iters)


def _leaf_exceptions(e: BaseException) -> list[BaseException]:
    """The real errors inside (nested) exception groups, which the MCP client's task group
    wraps around anything raised in its context."""
    if isinstance(e, BaseExceptionGroup):
        return [x for sub in e.exceptions for x in _leaf_exceptions(sub)]
    return [e]


def mcp_tool_params(tools: list[Any]) -> list[dict]:
    """MCP tool listings -> Messages API tool definitions (sorted by name for a stable,
    cacheable request prefix)."""
    return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in sorted(tools, key=lambda t: t.name)]


def make_anthropic_create(cfg: dict) -> Callable[..., Awaitable[Any]]:
    import anthropic

    client = anthropic.AsyncAnthropic()
    extra: dict[str, Any] = {}
    if cfg.get("fallbacks"):
        extra = {"betas": [cfg["fallback_beta"]], "fallbacks": cfg["fallbacks"]}

    async def create(**kw):
        return await client.beta.messages.create(
            model=cfg["model"], max_tokens=cfg["max_tokens"],
            output_config={"effort": cfg["effort"]},
            cache_control={"type": "ephemeral"}, **extra, **kw)

    return create


async def run_agent(question: str, cfg: dict, create: Callable[..., Awaitable[Any]] | None = None,
                    mcp_server: Any = None) -> RunLog:
    """Run one question to a final answer with the runtime named in the config:
    `claude_code` (headless Claude Code on the signed-in plan, `agent_cc.py`) or `sdk` (the
    Anthropic SDK loop below, billed to API credits). A test passing `create` or `mcp_server`
    always gets the SDK loop."""
    if cfg.get("runtime", "sdk") == "claude_code" and create is None and mcp_server is None:
        from orion_agent.agent_cc import run_agent_claude_code

        return await run_agent_claude_code(question, cfg)
    return await run_agent_sdk(question, cfg, create, mcp_server)


async def run_agent_sdk(question: str, cfg: dict,
                        create: Callable[..., Awaitable[Any]] | None = None,
                        mcp_server: Any = None) -> RunLog:
    """The SDK runtime. `mcp_server`: an in-process MCPServer for tests; default launches
    `cfg['mcp_server_module']` over stdio with this interpreter."""
    create = create or make_anthropic_create(cfg)
    server = mcp_server or StdioServerParameters(
        command=sys.executable, args=["-m", cfg["mcp_server_module"]], cwd=str(REPO_ROOT))
    log = RunLog(run_id=uuid.uuid4().hex[:12], question=question,
                 model_requested=cfg["model"],
                 config={k: v for k, v in cfg.items() if k != "system_prompt_text"},
                 started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    t_run = time.perf_counter()
    try:
        async with Client(server) as mcp:
            tools = mcp_tool_params((await mcp.list_tools()).tools)
            messages: list[dict] = [{"role": "user", "content": question}]
            for round_i in range(cfg["max_tool_rounds"]):
                t0 = time.perf_counter()
                resp = await create(system=cfg["system_prompt_text"], tools=tools,
                                    messages=messages)
                log.api_calls.append({
                    "round": round_i, "request_id": getattr(resp, "_request_id", None),
                    "model": getattr(resp, "model", None), "stop_reason": resp.stop_reason,
                    "usage": _usage(resp), "fallback": _fallback(resp),
                    "latency_s": round(time.perf_counter() - t0, 2),
                    "n_thinking_blocks": sum(b.type == "thinking" for b in resp.content)})
                messages.append({"role": "assistant", "content": resp.content})
                text = "".join(b.text for b in resp.content if b.type == "text")
                if resp.stop_reason != "tool_use":
                    log.final_text, log.stop = text, resp.stop_reason
                    break
                results = []
                for b in (b for b in resp.content if b.type == "tool_use"):
                    t1 = time.perf_counter()
                    r = await mcp.call_tool(b.name, b.input)
                    out = "".join(getattr(c, "text", "") for c in r.content)
                    log.tool_calls.append({"round": round_i, "id": b.id, "name": b.name,
                                           "input": b.input, "output": out,
                                           "is_error": bool(r.is_error),
                                           "latency_s": round(time.perf_counter() - t1, 3)})
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out,
                                    "is_error": bool(r.is_error)})
                messages.append({"role": "user", "content": results})
            else:
                log.stop = "max_tool_rounds"
    except Exception as e:  # noqa: BLE001 - a failed run is logged and scored, not fatal
        log.stop, log.error = "error", "; ".join(
            f"{type(x).__name__}: {x}" for x in _leaf_exceptions(e))
    log.duration_s = round(time.perf_counter() - t_run, 2)
    return log


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--config", default=str(AGENT_CONFIG))
    ap.add_argument("--log", help="write the run log (JSON) here")
    args = ap.parse_args()
    log = asyncio.run(run_agent(args.question, load_agent_config(args.config)))
    print(log.final_text or f"[{log.stop}] {log.error or ''}")
    for t in log.tool_calls:
        print(f"  tool {t['name']}({json.dumps(t['input'])}) error={t['is_error']}",
              file=sys.stderr)
    if args.log:
        Path(args.log).write_text(json.dumps(log.to_dict(), indent=2, default=str),
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
