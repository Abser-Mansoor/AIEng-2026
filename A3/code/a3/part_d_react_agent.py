"""
A3 Part D: run the ReAct agent (a3/react_agent.py) against the real MCP server.

    uv run python a3/part_d_react_agent.py               # challenge request
    uv run python a3/part_d_react_agent.py simple        # one tool call, then stop
    uv run python a3/part_d_react_agent.py faults        # challenge with injected faults
    uv run python a3/part_d_react_agent.py all           # all three
    uv run python a3/part_d_react_agent.py "any question"

Every iteration prints the LLM's reasoning (Thought), the tool it chose with
its arguments (Action), the tool result (Observation) and the next decision.
Traces are saved to A3/outputs/partD_<name>.txt / .json, and the raw MCP
traffic to partD_<name>_wire.jsonl.

The "faults" demo wraps the real LLM so that its first proposed action uses
a tool name that does not exist and its second uses malformed arguments.
It shows the application catching both and the LLM recovering.
"""

import asyncio
import json
import os
import subprocess
import sys
import time

from mcp import ClientSession
from mcp.client.stdio import stdio_client

# Part D defaults to a 3B non-thinking model: qwen3:1.7b could not write a usable
# multi-part answer and qwen3:4b took over 19 minutes per run on this CPU.
os.environ.setdefault("OLLAMA_MODEL", "qwen2.5:3b")

import llm  # noqa: E402
from common import OUTPUTS, server_params
from react_agent import MAX_STEPS, run_agent

# Hidden "thinking" is off by default: the prompt asks for an explicit
# "Thought:" line instead, which is the classic ReAct format and several times
# faster on a CPU. AGENT_THINK=1 turns qwen3's thinking channel back on.
THINK = os.environ.get("AGENT_THINK", "0") == "1"

CHALLENGE = ("I'm planning to visit the café with my cat. Can I sit outside, what food "
             "options are available, and are there any allergy considerations I should know about?")
SIMPLE = "What time do you close on Sunday?"


class FaultInjector:
    """Corrupt the real LLM's first two tool calls, to exercise error handling live."""

    def __init__(self):
        self.calls_seen = 0

    def __call__(self, messages, tools):
        reply = llm.chat(messages, tools, think=THINK)
        for call in reply["tool_calls"]:
            self.calls_seen += 1
            if self.calls_seen == 1:
                call["name"] = "lookup_cafe_info"            # a tool that does not exist
            elif self.calls_seen == 2:
                call["arguments"] = '{"query": "food menu", top_k: three'  # broken JSON
        return reply


async def run_demo(name: str, question: str, faults: bool = False) -> dict:
    wire_log = OUTPUTS / f"partD_{name}_wire.jsonl"
    wire_log.unlink(missing_ok=True)
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    async with stdio_client(server_params(wire_log), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            tools = llm.mcp_tools_to_llm_format(mcp_tools)
            # The whole-file `search` tool is not offered to the agent: its long results
            # get truncated in the history. search_sections replaces it.
            tools = [t for t in tools if t["function"]["name"] != "search"]
            # Tool exposure for the agent: hide search_sections' optional `source`
            # and `top_k` from the LLM. Small models guessed a file (filtering out the
            # answer) or asked for a single result, so the server's defaults are used.
            # Both stay available to any other MCP client.
            for t in tools:
                if t["function"]["name"] == "search_sections":
                    for hidden in ("source", "top_k"):
                        t["function"]["parameters"]["properties"].pop(hidden, None)

            out("=" * 78)
            out(f"ReAct agent demo: {name}{'  (fault injection ON)' if faults else ''}")
            out(f"LLM: {llm.MODEL} (thinking {'on' if THINK else 'off'})   MAX_STEPS: {MAX_STEPS}   "
                f"MCP tools: {[t.name for t in mcp_tools]}")
            out(f"User: {question}")
            out("=" * 78)

            t0 = time.time()
            result = await run_agent(
                question,
                tools,
                chat=(lambda m, t: llm.chat(m, t, think=THINK)) if not faults else FaultInjector(),
                call_tool=session.call_tool,
                select=llm.select,
                find_details=llm.find_details,
                log=out,
            )
            elapsed = time.time() - t0

    out("\n" + "=" * 78)
    out(f"Stopped by: {result['stopped_by']} after {result['steps']} iteration(s), {elapsed:.0f}s")
    calls = [(a["tool"], a["status"]) for e in result["trace"] for a in e["actions"]]
    out(f"Tool calls: {len(calls)} -> {calls}")
    out("=" * 78)
    out("FINAL ANSWER\n" + result["answer"])

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / f"partD_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    saved = {k: v for k, v in result.items() if k != "messages"}
    saved.update(question=question, model=llm.MODEL, seconds=round(elapsed, 1), history=result["messages"])
    (OUTPUTS / f"partD_{name}.json").write_text(json.dumps(saved, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    return result


async def main() -> None:
    arg = " ".join(sys.argv[1:]).strip() or "challenge"
    demos = {
        "challenge": [("challenge", CHALLENGE, False)],
        "simple": [("simple", SIMPLE, False)],
        "faults": [("faults", CHALLENGE, True)],
    }
    demos["all"] = demos["challenge"] + demos["simple"] + demos["faults"]
    for name, question, faults in demos.get(arg, [("custom", arg, False)]):
        await run_demo(name, question, faults)


if __name__ == "__main__":
    asyncio.run(main())
