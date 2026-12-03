"""
A3 Part C: the LLM-enabled RAG pipeline, traced end to end.

    uv run python a3/part_c_rag.py              # everything below
    uv run python a3/part_c_rag.py "question"   # one question, grounded mode

For every question the stages of steps/04_rag.py are printed in order:

  [1] user question
  [2] LLM call 1: question + MCP tool definitions -> the LLM picks a tool
  [3] MCP tools/call: the application runs that tool on the MCP server
  [4] retrieved context (the tool result)
  [5] LLM call 2: question + context -> the answer

Two configurations are compared on questions the documents cannot answer:

  starter  : the prompt from steps/04_rag.py; if the LLM skips the tool, its
             own reply is shown as the answer (as in src/client/main.py)
  grounded : the A3 safeguards
             - prompt-level: a system prompt that forbids outside knowledge,
               asks for citations, and gives a fixed "not in the documents" reply
             - application-level: if the LLM does not call a tool, the
               application retrieves anyway (search_sections) rather than
               letting the model answer from memory
"""

import asyncio
import json
import subprocess
import sys
import time

from mcp import ClientSession
from mcp.client.stdio import stdio_client

import llm
from common import OUTPUTS, first_tool_call, server_params, shorten

TOPIC_QUESTIONS = [
    ("hours", "What time do you close on Saturday, and is there a day you are closed?"),
    ("drinks + allergens", "How much is a cafe latte, and can I have it with oat milk?"),
    ("directions", "How do I get to the cafe from Kitasawa station?"),
    ("working / faq", "Can I work on my laptop there on a Friday evening?"),
    ("allergy", "I have a severe nut allergy. Is anything in the pastry case safe for me?"),
    ("history", "Why is the cafe called The Wandering Kettle?"),
]

UNANSWERABLE = [
    ("not in documents", "Do you offer a student discount?"),
    ("not in documents", "Do you serve beer or wine in the evening?"),
]

NOT_FOUND = "I'm sorry, the cafe's documents don't include that information."

STARTER_TEMPLATE = (
    "Answer the question using only the reference material below.\n\n"
    "[Reference]\n{context}\n\n[Question]\n{question}\n\n[Answer]"
)

GROUNDED_SYSTEM = (
    "You answer customer questions for The Wandering Kettle cafe.\n"
    "Rules:\n"
    "1. Use ONLY facts stated in the reference material. Never use outside knowledge "
    "and never guess prices, policies, opening times or menu items.\n"
    "2. After each fact, cite its source file in square brackets, e.g. [faq.txt].\n"
    f"3. If the reference material does not answer the question, reply exactly: \"{NOT_FOUND}\" "
    "and suggest asking the staff. Do not add anything else.\n"
    "4. If only part of the question is answered, answer that part and say clearly "
    "which part is not covered.\n"
    "Be brief."
)
GROUNDED_TEMPLATE = "[Reference]\n{context}\n\n[Question]\n{question}"


async def answer(session, tools: list[dict], question: str, mode: str, out) -> dict:
    """Run one question through the pipeline and print every stage."""
    record = {"question": question, "mode": mode}
    out(f"\n[1] user question ({mode}): {question}")

    # [2] LLM call 1: decide on a tool
    t0 = time.time()
    decision = llm.chat([{"role": "user", "content": question}], tools=tools, think=True)
    record["decision_seconds"] = round(time.time() - t0, 1)
    if decision["thinking"]:
        out(f"[2] LLM reasoning (excerpt): {' '.join(decision['thinking'].split())[:300]}")

    if decision["tool_calls"]:
        call = decision["tool_calls"][0]
        name, args = call["name"], call["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        out(f"[2] LLM tool decision: {name}({json.dumps(args, ensure_ascii=False)})"
            f"  [{record['decision_seconds']}s]")
    elif mode == "grounded":
        # Application-level safeguard: never answer without retrieval.
        name, args = "search_sections", {"query": question, "top_k": 3}
        out("[2] LLM did not call a tool -> safeguard: application retrieves anyway with "
            f"{name}({json.dumps(args)})")
    else:
        out(f"[2] LLM did not call a tool and answered directly [{record['decision_seconds']}s]")
        out(f"[5] answer: {decision['content']}")
        record.update(tool=None, answer=decision["content"])
        return record

    # [3] MCP tools/call, executed by the application, not the LLM
    result = await session.call_tool(name, args)
    context = result.content[0].text if result.content else ""
    out(f"[3] MCP tools/call {name} -> is_error={result.is_error}, {len(context)} chars")

    # [4] retrieved context
    sources = [ln for ln in context.splitlines() if ln.startswith("[") and "source:" in ln]
    out("[4] retrieved context: " + ("; ".join(s.strip() for s in sources) or context[:120]))

    # [5] LLM call 2: answer from the context
    if mode == "grounded":
        messages = [
            {"role": "system", "content": GROUNDED_SYSTEM},
            {"role": "user", "content": GROUNDED_TEMPLATE.format(context=context, question=question)},
        ]
    else:
        messages = [{"role": "user", "content": STARTER_TEMPLATE.format(context=context, question=question)}]
    t0 = time.time()
    reply = llm.chat(messages, think=False)
    record["answer_seconds"] = round(time.time() - t0, 1)
    out(f"[5] answer [{record['answer_seconds']}s]:\n    " + reply["content"].replace("\n", "\n    "))

    record.update(tool=name, arguments=args, sources=sources, answer=reply["content"])
    return record


async def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    single = " ".join(sys.argv[1:]).strip()
    tag = "single" if single else "full"
    wire_log = OUTPUTS / f"partC_wire_{tag}.jsonl"
    wire_log.unlink(missing_ok=True)

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    records = []
    async with stdio_client(server_params(wire_log), errlog=subprocess.DEVNULL) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = (await session.list_tools()).tools
            tools = llm.mcp_tools_to_llm_format(mcp_tools)
            out(f"LLM: {llm.MODEL}   MCP tools: {[t.name for t in mcp_tools]}")

            if single:
                records.append(await answer(session, tools, single, "grounded", out))
            else:
                out("\n" + "=" * 72 + "\nA. Questions on different cafe topics (grounded mode)\n" + "=" * 72)
                for topic, q in TOPIC_QUESTIONS:
                    out(f"\n--- topic: {topic}")
                    records.append(await answer(session, tools, q, "grounded", out))

                out("\n" + "=" * 72 + "\nB. Questions the documents cannot answer\n" + "=" * 72)
                for _, q in UNANSWERABLE:
                    for mode in ("starter", "grounded"):
                        records.append(await answer(session, tools, q, mode, out))

    out("\n" + "=" * 72 + "\nMCP wire trace of the first tool call (recorded by wire_tap.py)\n" + "=" * 72)
    for rec in first_tool_call(wire_log):
        out(f"--- {rec['dir']}\n{json.dumps(shorten(rec['msg'], 200), indent=2, ensure_ascii=False)}")

    (OUTPUTS / f"partC_rag_{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUTPUTS / f"partC_rag_{tag}.json").write_text(json.dumps(records, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
