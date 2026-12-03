"""
Small helpers shared by the A3 scripts (Parts A-D).

The scripts are run from the project root with uv, e.g.

    uv run python a3/part_a1_questions.py
"""

import os

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from pathlib import Path

import chromadb

from server.config import CONFIG
from server.indexer import (
    EMBEDDING_FUNCTION,
    index_documents,
    index_sections,
)

E5_QUERY_PREFIX = "query: "
E5_DOCUMENT_PREFIX = "passage: "

# Where the A3 scripts save their logs (A3/outputs).
OUTPUTS = Path(__file__).resolve().parent.parent.parent / "outputs"


def open_collections(rebuild: bool = False) -> tuple:
    """
    Open the two persistent collections, building them first if needed.

    documents: the starter's baseline, one vector per file
    sections:  the A3 improvement, one vector per titled section
    """
    chroma_path = Path(CONFIG["chroma_path"])
    client = chromadb.PersistentClient(path=str(chroma_path))
    names = [c.name for c in client.list_collections()]

    if rebuild or "documents" not in names:
        index_documents(CONFIG["documents_path"], chroma_path)
    if rebuild or "sections" not in names:
        index_sections(CONFIG["documents_path"], chroma_path)

    client = chromadb.PersistentClient(path=str(chroma_path))
    documents = client.get_collection("documents", embedding_function=EMBEDDING_FUNCTION)
    sections = client.get_collection("sections", embedding_function=EMBEDDING_FUNCTION)
    return documents, sections


def query(collection, question: str, top_k: int) -> list[dict]:
    """Run one semantic query and flatten ChromaDB's nested result lists."""
    r = collection.query(query_texts=[E5_QUERY_PREFIX + question], n_results=top_k)
    return [
        {
            "id": i,
            "text": d.removeprefix(E5_DOCUMENT_PREFIX),
            "meta": m,
            "distance": dist,
        }
        for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]


# =============================================================================
# MCP helpers (Parts B-D)
# =============================================================================

def server_params(wire_log: Path | None = None):
    """
    How to start the MCP server. With wire_log set, the server is started
    behind a3/wire_tap.py so every JSON-RPC line is recorded to that file.
    """
    import sys
    from mcp import StdioServerParameters

    server = ["uv", "run", "python", "-m", "server.main"]
    if wire_log is None:
        return StdioServerParameters(command=server[0], args=server[1:], env=dict(os.environ))
    tap = str(Path(__file__).with_name("wire_tap.py"))
    return StdioServerParameters(
        command=sys.executable,
        args=[tap, str(wire_log), "--", *server],
        env=dict(os.environ),
    )


def shorten(obj, max_len: int = 160):
    """Copy of a JSON value with long strings cut, for printing sanitized traces."""
    if isinstance(obj, str):
        return obj if len(obj) <= max_len else obj[:max_len] + f"... [{len(obj)} chars]"
    if isinstance(obj, dict):
        return {k: shorten(v, max_len) for k, v in obj.items()}
    if isinstance(obj, list):
        return [shorten(v, max_len) for v in obj]
    return obj


def print_wire_log(wire_log: Path, out=print, max_len: int = 160) -> None:
    """Print a recorded wire log, one JSON-RPC message per block."""
    import json

    for line in wire_log.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        msg = rec["msg"]
        label = msg.get("method") or ("error" if "error" in msg else "result")
        out(f"\n--- {rec['dir']}  t={rec['t']:.2f}s  id={msg.get('id', '-')}  {label}")
        out(json.dumps(shorten(msg, max_len), indent=2, ensure_ascii=False))


def first_tool_call(wire_log: Path) -> list[dict]:
    """The first tools/call request in a wire log and the response with the same id."""
    import json

    recs = [json.loads(line) for line in wire_log.read_text(encoding="utf-8").splitlines()]
    req = next((r for r in recs if r["msg"].get("method") == "tools/call"), None)
    if req is None:
        return []
    resp = next((r for r in recs if r["dir"] == "server->client" and r["msg"].get("id") == req["msg"]["id"]), None)
    return [req] + ([resp] if resp else [])
