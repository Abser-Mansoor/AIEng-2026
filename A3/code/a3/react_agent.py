"""
A3 Part D: an iterative ReAct agent over the MCP tools, written as a plain loop.

    while steps < MAX_STEPS:
        decision = ask_llm(messages, available_tools)       # Reason
        if decision is final_answer:
            return decision
        result = execute_selected_mcp_tool(decision)        # Act (by the app)
        messages += [tool_call, tool_result]                # Observe
    return safe_stop_message

No agent framework is used. The LLM only proposes an action; this module
validates it and the application executes it over MCP.

The final answer is extractive. When the LLM stops calling tools, it is asked,
for each part of the request, which retrieved sentences answer it. The
application then prints those sentences word for word with their sources, so
the answer cannot contain an invented fact. If a part is still not covered, the
LLM is sent back once to search with different words.

The outside dependencies are passed in, so the loop can be tested with fakes:

    chat(messages, tools)           -> {"content", "thinking", "tool_calls"}
    call_tool(name, arguments)      -> awaitable MCP CallToolResult
    select(part, numbered_listing)  -> {"ids": [int]}
    find_details(question)          -> ["cat", ...]  specific things the user names
"""

import asyncio
import json
import re
from typing import Awaitable, Callable

MAX_STEPS = 10                # hard limit on LLM decisions per question
MAX_COVERAGE_REJECTIONS = 2   # times "not all parts searched yet" may send the LLM back
MAX_GAP_RETRIES = 1           # times an unanswered part may send the LLM back to search again
MAX_OBSERVATION_CHARS = 1800  # observations are cut to bound context growth
TOOL_TIMEOUT_SECONDS = 120

SYSTEM_PROMPT = """You are the question-answering agent for The Wandering Kettle cafe.
You know nothing about this cafe except what the tools return.

Work in a loop, ONE tool call per turn. Start every reply with one short line
"Thought: ..." saying what you know so far and what is still missing.
1. Think: split the user's request into its parts and decide which part still has no evidence.
2. Act: call one tool for that one part. Prefer search_sections with a short query and an empty source.
   Keep the details that matter in the query (for example the kind of animal the customer is bringing).
3. Observe: read the result. If it did not answer that part, search again with different words.
   Then move on to the next part.

Do not repeat a search you have already made.
When every part of the request has been searched, stop calling tools and reply "Thought: done".
The application writes the answer from the retrieved sentences."""

NO_EVIDENCE_NUDGE = (
    "You have not retrieved any evidence yet. Use the tools to look up each part "
    "of the request before giving a final answer."
)


PLAN_PROMPT = (
    "Split the customer's message below into the separate questions it asks, at most 4. "
    "Write one question per line, each starting with '- ', and nothing else. Each question must "
    "make sense on its own: repeat any detail from the message that matters for it. Never add a "
    "question the customer did not ask.\n\nMessage: {question}"
)


def grounded_parts(parts: list[str], question: str) -> list[str]:
    """Drop planned questions that are mostly not in the user's own words (invented by the planner)."""
    def words(text):
        return [w.rstrip("s") for w in re.findall(r"[a-z]{4,}", text.lower())]
    said = set(words(question))
    return [p for p in parts if words(p) and sum(w in said for w in words(p)) * 2 >= len(words(p))]


def parse_plan(text: str) -> list[str]:
    """Turn the planner's reply into a list of short sub-questions.

    Only lines that are questions are kept, so stray reasoning text from the
    model cannot become a "part" that the coverage check then insists on.
    """
    parts = []
    # Some models put every question on one line, so also split after each "?".
    for line in re.sub(r"\?\s+", "?\n", text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if line.endswith("?") and len(line) < 200:
            parts.append(line)
    return parts[:4]


ONE_ACTION_NOTE = ("NOTE: only one tool call is executed per turn. Not executed this turn: {skipped}. "
                   "Call them in the next turns if you still need them.")


# =============================================================================
# The extractive final answer
# =============================================================================

def extract_sentences(text: str, default_source: str = "") -> list[tuple[str, str]]:
    """
    Split a tool result into (sentence, "file / SECTION") pairs. Price lines such
    as "Tuna and cucumber - $5.40" are kept as one sentence each; headings and
    document titles are dropped.
    """
    pairs = []
    for block in re.split(r"(?m)^(?=\[\d+\] source: )", text):
        head = re.match(r"\[\d+\] source: (\S+)(?: \| section: (.*?))? \(distance[^\n]*\n", block)
        if head:
            source = f"{head[1]} / {head[2]}" if head[2] else head[1]
            block = block[head.end():]
        elif default_source:
            source = default_source
        else:
            continue
        prose = []
        for line in block.splitlines():
            line = line.strip()
            if not line or line.startswith("The Wandering Kettle -") or line == line.upper():
                if prose:                       # a heading or blank line ends a paragraph
                    pairs += [(x, source) for x in re.split(r"(?<=[.!?])\s+", " ".join(prose))]
                    prose = []
            elif re.search(r"\$\d", line) and re.search(r" - \$\d+\.\d\d$", line):
                pairs.append((line, source))
            else:
                prose.append(line)
        if prose:
            pairs += [(x, source) for x in re.split(r"(?<=[.!?])\s+", " ".join(prose))]
    return pairs


def _mentions(word: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(word.rstrip('s'))}s?\b", text, flags=re.I) is not None


def select_evidence(parts: list[str], sentences: list[tuple[str, str]], select, cache: dict | None = None) -> list[dict]:
    """
    Ask the LLM, one retrieved section at a time, which of its lines answer each
    part. A section with at least one valid pick is quoted whole: the small model
    finds the right section far more reliably than the exact line. Ids that do
    not exist are ignored. cache avoids asking the same thing twice.
    """
    cache = {} if cache is None else cache
    sections: dict[str, list[str]] = {}
    for text, source in sentences:
        sections.setdefault(source, []).append(text)

    findings = []
    for part in parts:
        chosen = []
        for source, lines in sections.items():
            key = (part, source, tuple(lines))
            if key not in cache:
                listing = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
                ids = select(part, f"A cafe document section ({source}):\n{listing}").get("ids", [])
                cache[key] = any(isinstance(i, int) and 1 <= i <= len(lines) for i in ids)
            if cache[key]:
                chosen += [(line, source) for line in lines]
        findings.append({"part": part, "chosen": chosen})
    return findings


def unmentioned_details(details: list[str], question: str, findings: list[dict]) -> list[str]:
    """
    Which things the user named (say "cat") appear in none of the chosen
    sentences? A "detail" the LLM made up (not in the question) is ignored.
    """
    quoted = " ".join(text for f in findings for text, _ in f["chosen"])
    return [d for d in dict.fromkeys(x.strip().lower() for x in details)
            if d and _mentions(d, question) and not _mentions(d, quoted)]


def render_answer(findings: list[dict], unmentioned: list[str] = ()) -> str:
    """Build the final answer from the checked selections: quotes, never new text."""
    chosen = list(dict.fromkeys(c for f in findings for c in f["chosen"]))
    # Grouped by source rather than by part: the selector does not always file a
    # sentence under the right part, but its source is always right.
    chosen.sort(key=lambda c: c[1])      # stable: lines keep their order within a section
    confirmed = ["Confirmed:"] + ([f"- {text} [{source}]" for text, source in chosen] or ["- nothing"])
    missing = ["Not in the cafe documents:"]
    missing += [f"- No retrieved sentence answers: {f['part']}" for f in findings if not f["chosen"]]
    missing += [f"- \"{d}\": none of the sentences found mentions it, so treat anything above as related "
                "information, not as a confirmed answer about it. Please ask the staff." for d in unmentioned]
    if len(missing) == 1:
        missing.append("- nothing found missing")
    return "\n".join(confirmed + [""] + missing)


# =============================================================================
# Validating the action the LLM proposed
# =============================================================================

def parse_text_tool_calls(content: str) -> list[dict]:
    """
    Fallback for small models that write the call as text instead of using the
    function-calling channel, e.g. <tool_call>{"name": ..., "arguments": ...}</tool_call>.
    """
    calls = []
    for block in re.findall(r"<tool_call>(.*?)</tool_call>", content or "", flags=re.S):
        try:
            data = json.loads(block)
            calls.append({"name": data.get("name", ""), "arguments": data.get("arguments", {})})
        except ValueError:
            calls.append({"name": "<unparseable>", "arguments": block.strip()})
    return calls


def validate_arguments(arguments, schema: dict) -> tuple[dict | None, str | None]:
    """
    Check the LLM's arguments against the tool's MCP inputSchema.

    Returns (clean_arguments, None) on success or (None, error_message).
    Integers given as strings ("3") are converted; unknown keys are dropped.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            return None, f"arguments are not valid JSON: {arguments[:80]!r}"
    if not isinstance(arguments, dict):
        return None, f"arguments must be a JSON object, got {type(arguments).__name__}"

    props = schema.get("properties", {})
    clean = {}
    for key, value in arguments.items():
        if key not in props:
            continue  # dropped: the tool does not take it
        expected = props[key].get("type")
        if expected == "integer" and not isinstance(value, int):
            try:
                value = int(value)
            except (TypeError, ValueError):
                return None, f"argument '{key}' must be an integer, got {value!r}"
        elif expected == "string" and not isinstance(value, str):
            return None, f"argument '{key}' must be a string, got {value!r}"
        clean[key] = value

    missing = [k for k in schema.get("required", []) if k not in clean or clean[k] in ("", None)]
    if missing:
        return None, f"missing required argument(s): {missing}"
    return clean, None


# =============================================================================
# The loop
# =============================================================================

async def run_agent(
    question: str,
    tools: list[dict],
    chat: Callable[[list[dict], list[dict]], dict],
    call_tool: Callable[[str, dict], Awaitable],
    select: Callable[[str, str], dict],
    find_details: Callable[[str], list] = lambda question: [],
    max_steps: int = MAX_STEPS,
    log: Callable[[str], None] = print,
    plan: bool = True,
) -> dict:
    """
    Answer one question with a Reason -> Act -> Observe loop.

    Returns {"answer", "stopped_by", "steps", "trace", "messages"}.
    """
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}

    # ------------------------------------------------------------------ Plan
    # One LLM call (no tools) splits the request into parts. The parts are
    # shown to the model in every progress note and drive the coverage check.
    parts: list[str] = []
    if plan:
        reply = await asyncio.to_thread(chat, [{"role": "user", "content": PLAN_PROMPT.format(question=question)}], [])
        parts = grounded_parts(parse_plan(reply["content"]), question)
        log("Plan         : " + " | ".join(parts) if parts else "Plan         : (none)")

    details = await asyncio.to_thread(find_details, question)
    if details:
        log(f"Details named: {', '.join(details)}")

    user_text = question
    if parts:
        user_text += "\n\nParts to cover:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
    trace: list[dict] = []
    searches_done: list[str] = []   # queries of successful calls, for progress + coverage
    sentences: list[tuple[str, str]] = []   # everything retrieved, for the final answer
    seen_calls: dict[str, int] = {}   # canonical call -> step it was first made
    successful_calls = 0
    nudged = False
    rejections = 0
    gap_retries = 0
    selections: dict = {}                    # (part, section) -> is it relevant?

    for step in range(1, max_steps + 1):
        # ---------------------------------------------------------------- Reason
        reply = await asyncio.to_thread(chat, messages, tools)
        calls = reply["tool_calls"] or parse_text_tool_calls(reply["content"])
        # The reasoning: the model's thinking channel if it has one, otherwise
        # the "Thought:" line the prompt asks for at the top of every reply.
        content = reply["content"] or ""
        m = re.match(r"\s*Thought:\s*(.*?)(?:\n\s*\n|\n(?=Confirmed)|$)", content, flags=re.S | re.I)
        thought = " ".join((reply.get("thinking") or (m.group(1) if m else "")).split())
        if m:
            reply = dict(reply, content=content[m.end():].strip())
        entry = {"step": step, "thought": thought, "actions": []}
        trace.append(entry)
        log(f"\n=== Iteration {step} ===")
        if thought:
            log(f"Thought      : {thought[:400]}{'...' if len(thought) > 400 else ''}")

        # ---------------------------------------------------- Final answer?
        if not calls:
            if successful_calls == 0 and not nudged:
                # Safeguard: an answer with no evidence behind it is not accepted.
                nudged = True
                entry["decision"] = "answered without evidence -> rejected, asked to use tools"
                log("Decision     : final answer with no evidence -> rejected (nudge to use tools)")
                messages.append({"role": "assistant", "content": reply["content"]})
                messages.append({"role": "user", "content": NO_EVIDENCE_NUDGE})
                continue
            if parts and len(searches_done) < len(parts) and rejections < MAX_COVERAGE_REJECTIONS:
                rejections += 1
                problem = (f"the request has {len(parts)} parts ({'; '.join(parts)}) but only "
                           f"{len(searches_done)} search(es) were made ({'; '.join(searches_done)})")
                entry["decision"] = f"stop rejected by coverage check: {problem}"
                log(f"Decision     : stop REJECTED by coverage check ({problem})")
                messages.append({"role": "assistant", "content": reply["content"]})
                messages.append({"role": "user", "content":
                                 f"Not finished: {problem}. Search for each remaining part now."})
                continue

            # Which retrieved sentences answer each part?
            findings = await asyncio.to_thread(select_evidence, parts or [question], sentences, select, selections)
            unmentioned = unmentioned_details(details, question, findings)
            for f in findings:
                log(f"Check        : {f['part']} -> {len(f['chosen'])} sentence(s)")
            gaps = [f["part"] for f in findings if not f["chosen"]]
            gaps += [f"nothing retrieved mentions '{d}' (search for the general category that '{d}' belongs to)"
                     for d in unmentioned]
            if gaps and gap_retries < MAX_GAP_RETRIES and step < max_steps:
                gap_retries += 1
                wanted = "; ".join(gaps)
                entry["decision"] = f"not covered yet -> search again: {wanted}"
                log(f"Decision     : not covered yet, asked to search again: {wanted}")
                messages.append({"role": "assistant", "content": reply["content"]})
                messages.append({"role": "user", "content":
                                 f"Not answered yet: {wanted}. Search once more with a query you have NOT used "
                                 f"({'; '.join(searches_done)} are already done). Use more general words."})
                continue

            answer = render_answer(findings, unmentioned)
            entry["decision"] = "final answer"
            log("Decision     : FINAL ANSWER")
            return {"answer": answer, "stopped_by": "final_answer", "steps": step, "findings": findings,
                    "unmentioned": unmentioned, "trace": trace,
                    "messages": messages + [{"role": "assistant", "content": answer}]}

        # One action per iteration: run the first proposed call, report the rest.
        skipped = [f"{c['name']}({c['arguments'] if isinstance(c['arguments'], str) else json.dumps(c['arguments'], ensure_ascii=False)})"
                   for c in calls[1:]]
        calls = calls[:1]
        entry["decision"] = "call tool"
        entry["skipped"] = skipped
        assistant_calls = []
        tool_messages = []

        # ------------------------------------------------------------------ Act
        for call in calls:
            name, raw_args = call["name"], call["arguments"]
            log(f"Action       : {name}({json.dumps(raw_args, ensure_ascii=False) if not isinstance(raw_args, str) else raw_args})")

            status = "ok"
            args = None
            if name not in schemas:
                status = "invalid_tool"
                observation = (f"ERROR: there is no tool named '{name}'. "
                               f"Available tools: {', '.join(schemas)}.")
            else:
                args, problem = validate_arguments(raw_args, schemas[name])
                if problem:
                    status = "invalid_arguments"
                    observation = f"ERROR: {problem}. inputSchema: {json.dumps(schemas[name].get('properties', {}))}"
                else:
                    key = f"{name}:{json.dumps(args, sort_keys=True)}"
                    if key in seen_calls:
                        status = "repeated"
                        observation = (f"NOTE: this exact call was already made at iteration "
                                       f"{seen_calls[key]}; its result is in the history above. "
                                       "Search for something else, or give the final answer.")
                    else:
                        seen_calls[key] = step
                        try:
                            result = await asyncio.wait_for(call_tool(name, args), TOOL_TIMEOUT_SECONDS)
                            text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
                            if result.is_error:
                                status = "tool_error"
                                observation = f"ERROR from tool {name}: {text}"
                            else:
                                successful_calls += 1
                                searches_done.append(str(args.get("query") or args.get("name") or name))
                                found = extract_sentences(text, str(args.get("name", "")) if name == "get_document" else "")
                                sentences += [s for s in found if s not in sentences]
                                observation = text or "(the tool returned no text)"
                        except Exception as exc:  # network, timeout, server crash...
                            status = "tool_exception"
                            observation = f"ERROR: calling {name} failed: {type(exc).__name__}: {exc}"

            if len(observation) > MAX_OBSERVATION_CHARS:
                observation = observation[:MAX_OBSERVATION_CHARS] + "\n...[observation truncated]"
            if parts:
                observation += (f"\nPROGRESS: parts of the request: {'; '.join(parts)}. "
                                f"Searches made so far: {'; '.join(searches_done) or 'none'}.")
                if len(searches_done) >= len(parts):
                    observation += ' Every part has had a search: stop calling tools and reply "Thought: done".'
            if skipped:
                observation += "\n" + ONE_ACTION_NOTE.format(skipped="; ".join(skipped))
                log(f"Skipped      : {skipped} (one action per iteration)")

            short = " ".join(observation.split())
            log(f"Observation  : [{status}] {short[:300]}{'...' if len(short) > 300 else ''}")
            entry["actions"].append({"tool": name, "arguments": raw_args, "validated_arguments": args,
                                     "status": status, "observation": observation})

            assistant_calls.append({"function": {"name": name,
                                                 "arguments": args if args is not None else {}}})
            tool_messages.append({"role": "tool", "tool_name": name, "content": observation})

        # -------------------------------------------------------------- Observe
        # The call and its result go back into the history for the next decision.
        messages.append({"role": "assistant", "content": reply["content"], "tool_calls": assistant_calls})
        messages.extend(tool_messages)

    # ------------------------------------------------------------- Safe stop
    sources = sorted({line.split("(distance")[0].split("source: ", 1)[1].strip()
                      for e in trace for a in e["actions"] if a["status"] == "ok"
                      for line in a["observation"].splitlines() if "source: " in line})
    answer = (f"I could not finish this request within {max_steps} steps, so I am not giving "
              "an answer that might be incomplete or wrong. "
              + (f"Sections consulted so far: {'; '.join(sources)}. " if sources else "")
              + "Please ask the cafe staff directly.")
    log(f"\nStopped: reached MAX_STEPS={max_steps}")
    return {"answer": answer, "stopped_by": "max_steps", "steps": max_steps,
            "trace": trace, "messages": messages}
