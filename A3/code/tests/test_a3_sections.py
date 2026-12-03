"""
A3 tests: section-level chunking (Part A improvement) and the search_sections tool.
"""

from server.indexer import split_into_sections
from server.main import mcp


def test_split_into_sections_uses_headings():
    content = "Cafe - FAQ\n\nANIMALS\n\nDogs on the terrace.\n\nPAYMENT\n\nCash only.\n"
    chunks = split_into_sections("faq.txt", content)

    assert [c["metadata"]["section"] for c in chunks] == ["ANIMALS", "PAYMENT"]
    assert chunks[0]["id"] == "faq.txt#0"
    # Every chunk repeats the document title so it reads on its own.
    assert chunks[1]["text"].startswith("Cafe - FAQ\nPAYMENT")
    assert chunks[0]["metadata"]["source"] == "faq.txt"


async def test_search_sections_returns_the_section():
    result = await mcp.call_tool("search_sections", {"query": "Can I bring my dog?", "top_k": 1})
    text = result.content[0].text
    assert "section: ANIMALS" in text
    assert "faq.txt" in text


async def test_search_sections_source_filter():
    result = await mcp.call_tool(
        "search_sections", {"query": "milk", "top_k": 2, "source": "allergens.txt"}
    )
    text = result.content[0].text
    assert "allergens.txt" in text
    assert "menu_drinks.txt" not in text


async def test_search_sections_unknown_source_is_a_tool_error():
    # In-process the SDK raises ToolError; over the wire the server sends it as
    # a result with isError: true (see outputs/partD_*_wire.jsonl).
    import pytest
    from mcp.server.mcpserver.exceptions import ToolError

    with pytest.raises(ToolError, match="Valid sources: .*menu_food.txt"):
        await mcp.call_tool("search_sections", {"query": "milk", "source": "menu.txt"})
