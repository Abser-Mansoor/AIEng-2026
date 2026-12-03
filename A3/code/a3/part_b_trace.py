"""
A3 Part B, items 9-10: the MCP server, client and tools, and one traced tool call.

    uv run python a3/part_b_trace.py

The client is the official SDK's ClientSession. The server (server/main.py)
is started behind a3/wire_tap.py, which records every JSON-RPC line, so the
trace below is exactly what crossed the stdio pipe, not a reconstruction.

Exchanges made:
  1. initialize (+ notifications/initialized)   handshake
  2. tools/list                                  discovery
  3. tools/call search_sections                  a successful call
  4. tools/call with an unknown tool name        how errors come back
"""

import asyncio
import subprocess

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from common import OUTPUTS, print_wire_log, server_params


async def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    wire_log = OUTPUTS / "partB_wire.jsonl"
    wire_log.unlink(missing_ok=True)

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    async with stdio_client(server_params(wire_log), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            out(f"MCP server : {info.server_info.name} (protocol {info.protocol_version})")
            out("MCP client : mcp.ClientSession (official Python SDK), over stdio")

            tools = (await session.list_tools()).tools
            out(f"Tools      : {len(tools)}")
            for t in tools:
                out(f"  - {t.name}({', '.join(t.input_schema.get('properties', {}))})"
                    f"  required={t.input_schema.get('required', [])}")

            out("\nClient calls search_sections(query='Can I bring my dog?', top_k=1)")
            result = await session.call_tool("search_sections", {"query": "Can I bring my dog?", "top_k": 1})
            out(f"  is_error={result.is_error}")
            out("  text:\n    " + result.content[0].text.strip().replace("\n", "\n    "))

            out("\nClient calls a tool that does not exist: order_coffee(size='large')")
            bad = await session.call_tool("order_coffee", {"size": "large"})
            out(f"  is_error={bad.is_error}  text={bad.content[0].text!r}")

    out("\n" + "=" * 72)
    out("Wire trace (recorded by wire_tap.py; long strings shortened)")
    out("=" * 72)
    print_wire_log(wire_log, out)

    (OUTPUTS / "partB_trace.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
