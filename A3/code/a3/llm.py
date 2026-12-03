"""
The LLM, behind one small function, for Parts C and D.

    chat(messages, tools=None, think=True) -> {"content", "thinking", "tool_calls"}

tool_calls is a list of {"name": str, "arguments": dict | str}. The model
only *proposes* calls here; the application decides whether and how to run
them over MCP.

The backend is Ollama, as in the starter project (steps/04_rag.py), with the
model taken from OLLAMA_MODEL (default qwen3:1.7b).
"""

import os

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")

# Fixed sampling so runs are repeatable enough to compare.
# num_gpu=0 keeps the model on the CPU. Measured on the dev machine (GTX 750 Ti,
# 2 GB): all layers on the GPU runs out of memory; Ollama's automatic 80/20
# CPU/GPU split was no faster (14.3 vs 14.6 tokens/s) and halved prompt speed.
OPTIONS = {"temperature": 0, "seed": 7, "num_ctx": 8192,
           "num_gpu": int(os.environ.get("OLLAMA_NUM_GPU", "0"))}


def mcp_tools_to_llm_format(mcp_tools: list) -> list[dict]:
    """MCP tool definitions -> the function-calling format the LLM API expects."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": (t.description or "").strip(),
                "parameters": t.input_schema,
            },
        }
        for t in mcp_tools
    ]


def chat(messages: list[dict], tools: list[dict] | None = None, think: bool = True) -> dict:
    """One LLM call. Returns the reply as plain Python data."""
    import ollama

    response = ollama.chat(
        model=MODEL,
        messages=messages,
        tools=tools or None,
        think=think,
        options=OPTIONS,
    )
    msg = response.message
    content = (msg.content or "").strip()
    thinking = (getattr(msg, "thinking", None) or "").strip()
    # With think=False some qwen3 sizes still reason inside the content and close
    # it with </think>. Move that reasoning out so only the reply is parsed.
    if "</think>" in content:
        leaked, content = content.rsplit("</think>", 1)
        thinking = (thinking + "\n" + leaked.replace("<think>", "")).strip()
        content = content.strip()
    return {
        "content": content,
        "thinking": thinking,
        "tool_calls": [
            {"name": c.function.name, "arguments": c.function.arguments}
            for c in (msg.tool_calls or [])
        ],
    }


def _structured(prompt: str, schema: dict) -> dict:
    """One call with Ollama structured output (the reply must match the JSON schema)."""
    import json

    import ollama

    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=schema,
        think=False,
        options={**OPTIONS, "num_predict": 300},
    )
    try:
        return json.loads(response.message.content)
    except ValueError:            # cut off or not JSON
        return {}


def select(part: str, listing: str) -> dict:
    """Which numbered lines of one retrieved section answer this part?"""
    return _structured(
        f"{listing}\n\nCustomer question: {part}\n\n"
        "ids: the numbers of the lines that help answer the question, including a closely related rule "
        "(for example about a different animal). Empty list if this section is about something else.",
        {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"}}},
         "required": ["ids"]},
    )


def find_details(question: str) -> list[str]:
    """The particular animals, foods, people or things the customer names."""
    reply = _structured(
        f"Message: {question}\n\nWho or what is the customer bringing with them, and what particular food or "
        "drink do they name? List single words from the message. Empty list if none.",
        {"type": "object", "properties": {"names": {"type": "array", "items": {"type": "string"}}},
         "required": ["names"]},
    )
    return [str(n) for n in reply.get("names", [])][:5]
