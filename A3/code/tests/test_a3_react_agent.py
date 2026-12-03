"""
A3 Part D tests: the ReAct loop, driven by a scripted LLM and a fake MCP session.

No LLM or server is needed. Each test feeds the loop a fixed list of LLM
decisions and checks what the application did with them.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "a3"))

from react_agent import (extract_sentences, parse_text_tool_calls, render_answer,  # noqa: E402
                         run_agent, select_evidence, validate_arguments)
from react_agent import grounded_parts  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "search_sections", "parameters": {
        "type": "object", "required": ["query"],
        "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"},
                       "source": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "list_documents", "parameters": {
        "type": "object", "properties": {}}}},
]


GOOD = "Thought: done"   # the LLM stops calling tools; the app writes the answer


def pick_first(part, listing):
    return {"ids": [1]}


def decision(content="", *calls):
    return {"content": content, "thinking": "", "tool_calls": [{"name": n, "arguments": a} for n, a in calls]}


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def __call__(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0)


class FakeServer:
    def __init__(self, fail=False, is_error=False):
        self.calls, self.fail, self.is_error = [], fail, is_error

    async def __call__(self, name, args):
        self.calls.append((name, args))
        if self.fail:
            raise ConnectionError("server went away")
        text = ("[1] source: faq.txt | section: ANIMALS (distance: 0.17)\n"
                "The Wandering Kettle - Questions\nANIMALS\nDogs are welcome on the terrace. There is a water bowl.")
        return SimpleNamespace(content=[SimpleNamespace(text=text)], is_error=self.is_error)


async def run(llm, server, max_steps=8, plan=False, select=pick_first,
              details=(), question="q"):
    return await run_agent(question, TOOLS, llm, server, select, lambda q: list(details), max_steps=max_steps, log=lambda s: None, plan=plan)


async def test_multiple_tool_calls_then_final_answer():
    llm = ScriptedLLM(
        decision("", ("search_sections", {"query": "animals"})),
        decision("", ("search_sections", {"query": "food"})),
        decision(GOOD),
    )
    server = FakeServer()
    result = await run(llm, server)

    assert result["stopped_by"] == "final_answer" and result["steps"] == 3
    assert server.calls == [("search_sections", {"query": "animals"}), ("search_sections", {"query": "food"})]
    # History grows: the 3rd LLM call saw both tool calls and both observations.
    roles = [m["role"] for m in llm.seen[2]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool"]


async def test_invalid_tool_name_is_not_executed_and_reported_back():
    llm = ScriptedLLM(
        decision("", ("find_menu", {"query": "food"})),
        decision("", ("search_sections", {"query": "food"})),
        decision(GOOD),
    )
    server = FakeServer()
    result = await run(llm, server)

    assert server.calls == [("search_sections", {"query": "food"})]
    first = result["trace"][0]["actions"][0]
    assert first["status"] == "invalid_tool" and "Available tools" in first["observation"]


async def test_malformed_and_mistyped_arguments():
    llm = ScriptedLLM(
        decision("", ("search_sections", "{query: dogs")),          # not JSON
        decision("", ("search_sections", {"top_k": 2})),             # missing query
        decision("", ("search_sections", {"query": "dogs", "top_k": "two"})),  # bad int
        decision("", ("search_sections", {"query": "dogs", "top_k": "2", "colour": "red"})),
        decision(GOOD),
    )
    server = FakeServer()
    result = await run(llm, server)

    statuses = [a["status"] for e in result["trace"] for a in e["actions"]]
    assert statuses == ["invalid_arguments"] * 3 + ["ok"]
    # "2" coerced to 2, unknown key dropped
    assert server.calls == [("search_sections", {"query": "dogs", "top_k": 2})]


async def test_tool_exception_and_tool_error_do_not_crash_the_loop():
    for server, status in ((FakeServer(fail=True), "tool_exception"), (FakeServer(is_error=True), "tool_error")):
        llm = ScriptedLLM(decision("", ("search_sections", {"query": "x"})), *[decision(GOOD)] * 4)
        result = await run(llm, server)
        assert result["trace"][0]["actions"][0]["status"] == status
        assert result["trace"][0]["actions"][0]["observation"].startswith("ERROR")


async def test_repeated_call_is_not_executed_twice():
    llm = ScriptedLLM(
        decision("", ("search_sections", {"query": "dogs"})),
        decision("", ("search_sections", {"query": "dogs"})),
        decision(GOOD),
    )
    server = FakeServer()
    result = await run(llm, server)
    assert len(server.calls) == 1
    assert result["trace"][1]["actions"][0]["status"] == "repeated"


async def test_answer_without_evidence_is_rejected_once():
    llm = ScriptedLLM(
        decision("Sure, cats are welcome!"),
        decision("", ("search_sections", {"query": "cats"})),
        decision(GOOD),
    )
    result = await run(llm, FakeServer())
    assert result["trace"][0]["decision"].startswith("answered without evidence")
    assert "Dogs are welcome on the terrace. [faq.txt / ANIMALS]" in result["answer"]


async def test_max_steps_returns_safe_stop_message():
    llm = ScriptedLLM(*[decision("", ("search_sections", {"query": f"q{i}"})) for i in range(3)])
    result = await run(llm, FakeServer(), max_steps=3)
    assert result["stopped_by"] == "max_steps"
    assert "could not finish" in result["answer"]
    assert "faq.txt | section: ANIMALS" in result["answer"]


def test_text_tool_call_fallback():
    calls = parse_text_tool_calls('<tool_call>{"name": "list_documents", "arguments": {}}</tool_call>')
    assert calls == [{"name": "list_documents", "arguments": {}}]


def test_validate_arguments_accepts_json_string():
    args, problem = validate_arguments('{"query": "tea"}', TOOLS[0]["function"]["parameters"])
    assert problem is None and args == {"query": "tea"}


async def test_only_one_action_runs_per_iteration():
    llm = ScriptedLLM(
        decision("", ("search_sections", {"query": "terrace"}), ("search_sections", {"query": "food"})),
        decision("", ("search_sections", {"query": "food"})),
        decision(GOOD),
    )
    server = FakeServer()
    result = await run(llm, server)
    assert server.calls == [("search_sections", {"query": "terrace"}), ("search_sections", {"query": "food"})]
    assert result["trace"][0]["skipped"] == ['search_sections({"query": "food"})']
    assert "only one tool call is executed" in result["trace"][0]["actions"][0]["observation"]


async def test_plan_drives_the_coverage_check():
    llm = ScriptedLLM(
        decision("- Can I sit outside?\n- What food is there?"),        # plan
        decision("", ("search_sections", {"query": "terrace"})),
        decision(GOOD),                                                    # too early: 1 search, 2 parts
        decision("", ("search_sections", {"query": "food"})),
        decision(GOOD),
    )
    server = FakeServer()
    result = await run(llm, server, plan=True, question="Can I sit outside, and what food is there?")
    assert "2 parts" in result["trace"][1]["decision"]
    assert len(server.calls) == 2 and result["stopped_by"] == "final_answer"
    # the model sees the parts in its first user message and progress in observations
    assert "Parts to cover" in llm.seen[1][1]["content"]
    assert "PROGRESS" in result["trace"][0]["actions"][0]["observation"]


def test_extract_sentences_keeps_price_lines_and_drops_headings():
    text = ("[1] source: menu_food.txt | section: SANDWICHES (distance: 0.15)\n"
            "The Wandering Kettle - Food Menu\nSANDWICHES\nHam and comte on baguette - $5.80\n"
            "Sandwiches are made to order\nand take eight minutes.\n")
    assert extract_sentences(text) == [
        ("Ham and comte on baguette - $5.80", "menu_food.txt / SANDWICHES"),
        ("Sandwiches are made to order and take eight minutes.", "menu_food.txt / SANDWICHES")]


async def test_unmentioned_detail_sends_the_llm_back_to_search_once():
    llm = ScriptedLLM(
        decision("", ("search_sections", {"query": "cat"})),
        decision(GOOD),
        decision("", ("search_sections", {"query": "animals"})),
        decision(GOOD),
    )
    result = await run(llm, FakeServer(), question="Can I bring my cat?", details=["cat", "parrot"],
                       select=lambda part, listing: {"ids": [1, 99]})
    assert result["trace"][1]["decision"].startswith("not covered yet")
    assert result["steps"] == 4 and result["stopped_by"] == "final_answer"
    assert result["unmentioned"] == ["cat"]          # "parrot" is not in the question
    assert '"cat": none of the sentences found mentions it' in result["answer"]
    assert "Dogs are welcome on the terrace. [faq.txt / ANIMALS]" in result["answer"]


def test_nonexistent_ids_are_dropped_and_the_part_is_reported_missing():
    sentences = [("Dogs are welcome.", "faq.txt / ANIMALS")]
    findings = select_evidence(["Can I bring my dog?"], sentences, lambda p, l: {"ids": [0, 5]})
    assert findings == [{"part": "Can I bring my dog?", "chosen": []}]
    assert "No retrieved sentence answers: Can I bring my dog?" in render_answer(findings)


def test_invented_plan_questions_are_dropped():
    parts = ["What time do you close on Sunday?", "What store are you referring to?"]
    assert grounded_parts(parts, "What time do you close on Sunday?") == parts[:1]
