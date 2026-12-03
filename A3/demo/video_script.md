# Video demo script (target 12–15 minutes)

Record the terminal + editor side by side. Before recording:

```bash
cd A3/code
export PATH=$PWD/../.tools/bin:$PATH        # uv
ollama serve &                               # if not running; qwen3:1.7b and qwen2.5:3b pulled
uv run python -m server.indexer              # builds both collections
```

Tip: the LLM runs on the CPU (~15 tokens/s), so a ReAct run takes a few minutes. Either let it run
and cut the wait in editing, or run it live and then scroll through the saved trace in
`A3/outputs/partD_challenge.txt`.

---

## 0. Intro (30 s)
- "Assistant for a fictional café, The Wandering Kettle. Seven text files. Four layers:
  vector search → MCP → LLM RAG → ReAct agent." Show `data/documents/` and `A3/README.md` table
  of changes.

## Part A — RAG pipeline (≈4 min)

**Item 1 – run the vector DB example**
```bash
uv run python steps/01_chromadb.py
```
Point at: 7 files → 7 vectors of 384 dimensions; the Friday-closing query; the "warm drink / freezing"
query hits `menu_drinks.txt` though none of those words are in the file; the manual numpy cosine
distance equals ChromaDB's.

**Item 2 – how documents flow** (open `src/server/indexer.py`, then `src/server/main.py`)
- Load: `load_text_files()` globs `*.txt`, one file = one record, id = filename.
- Embed: `SentenceTransformerEmbeddingFunction("intfloat/multilingual-e5-small")` is attached to the
  collection, so `collection.add(documents=...)` embeds automatically. `passage: ` prefix on documents,
  `query: ` on queries (E5 convention).
- Store: `chromadb.PersistentClient(path=chroma_db)` → collection `documents` (+ metadata `source`).
- Search: `collection.query(query_texts=["query: ..."], n_results=top_k)` → embeds the query,
  nearest neighbours by cosine distance (HNSW index), returns ids/documents/metadatas/distances.

**Item 3 – ≥5 test questions** (Video only)
```bash
uv run python a3/part_a1_questions.py
```
For each question read out: top-3 files, distances, verdict. Highlight: 8/9 correct file first,
9/9 in top-3; the miss is "What vegan food can I order?" — `menu_food.txt` beats `allergens.txt`
(the food menu *sounds* more like "food" even though the vegan list lives in the allergy file);
the Japanese question still finds `faq.txt` (multilingual model).

**Item 4 – roles + semantic vs keyword**
```bash
uv run python a3/part_a2_semantic_vs_keyword.py
```
- Embedding model = turns text into a 384-d meaning vector. Vector DB = stores vectors + text + metadata,
  finds nearest neighbours fast. Similarity search = cosine distance (smaller = closer). Top-K = how many
  neighbours come back (recall vs noise/context size trade-off).
- Example: "Are pets allowed?" — the FAQ says "Dogs … animals", never "pets"/"allowed". Exact
  keyword match: 0 sections; overlap ranking picks an unrelated section; semantic search → `faq.txt / ANIMALS`.
  Same for "pay with my phone" → PAYMENT ("QR payment apps"), "coeliac" → WITHOUT WHEAT.
  Be honest about the one miss: "plug in my laptop" → CAN I STAY AND WORK (neighbouring section).

**Item 5 – improvement + comparison**
```bash
uv run python a3/part_a3_chunking_eval.py
```
Show `split_into_sections()` and the metadata. Read the results table: answering file ranked 1st
16/18 → 18/18; context per query 4,303 → ~1,075 chars (4× smaller); precision 7.8 % → 27 %. Trade-off:
multi-part questions need larger top_k (sweep table). Metadata filter demo (`topic = allergy`).

## Part B — MCP (≈3 min)

**Items 6–7 – raw JSON-RPC**
```bash
uv run python steps/02_mcp_raw.py
```
Point at each line: `initialize` (id 1: protocolVersion, capabilities, clientInfo → serverInfo,
server capabilities incl. `tools`), `notifications/initialized` (no id → notification, no reply),
`tools/list` (discovery: name, description, `inputSchema`), `tools/call` (invocation: name +
arguments → `content` array). Transport = one JSON object per line on stdin/stdout; server logs go to stderr.

**Items 8–9 – SDK**
```bash
uv run python steps/03_mcp_sdk.py
```
Server = `src/server/main.py` (`MCPServer("rag-search-server")`, tools registered with `@mcp.tool()`).
Client = `ClientSession` over `stdio_client` (spawns server as child process). Tools: `search`,
`search_sections` (mine), `list_documents`, `get_document`.

**Item 10 – trace one call**
```bash
uv run python a3/part_b_trace.py
```
Explain `wire_tap.py` (proxy that records the real bytes). Follow id=3: client `tools/call
search_sections {"query": "Can I bring my dog?", "top_k": 1}` → server runs ChromaDB query →
response id=3 with `content[0].text` = ANIMALS section, `isError: false`. Then id=4 unknown tool →
`isError: true` (a tool-level error, not a JSON-RPC protocol error).

**Item 11 – MCP vs the tool**
"MCP is the plug, not the appliance." It standardises discovery (`tools/list`) and invocation
(`tools/call`) — message shapes, ids, schemas, transport. The search itself is ordinary Python +
ChromaDB inside `search_sections()`; swap ChromaDB for SQL and the MCP messages don't change.

## Part C — LLM + RAG (≈3 min)

**Item 12**
```bash
uv run python steps/04_rag.py
```
**Items 13–15**
```bash
uv run python a3/part_c_rag.py
```
(or play `A3/outputs/partC_rag_full.txt`). Walk one question through the five printed stages:
[1] question → [2] LLM sees the tool schemas (converted from MCP `inputSchema`) and returns a
`tool_calls` entry → [3] the *application* sends MCP `tools/call` → [4] retrieved text →
[5] second LLM call writes the answer from that text. Cover the 6 topics.
Unanswerable: "Do you offer a student discount?" / "beer or wine" — compare starter vs grounded
prompt (see report Part C for what happened), and explain both safeguards: system prompt with a fixed
"not in the documents" reply + citations, and the application forcing retrieval when the LLM skips the tool.

## Part D — ReAct agent (≈5 min)

Open `a3/react_agent.py` and map the code to the pseudocode in the brief: `chat()` = Reason,
`call_tool()` run by the application = Act, appending the assistant `tool_calls` and `role: tool`
messages = Observe. Show `MAX_STEPS`, `validate_arguments`, the unknown-tool branch, try/except,
the repeated-call cache, the coverage check and the safe stop. Explain that the final answer is
extractive: the LLM picks relevant sections, the application quotes them.

```bash
uv run python a3/part_d_react_agent.py challenge   # several tool calls
uv run python a3/part_d_react_agent.py simple      # one call, then stops
uv run python a3/part_d_react_agent.py faults      # invalid tool + malformed arguments, recovers
uv run pytest tests/test_a3_react_agent.py -v      # every safeguard, deterministic
```

Each run takes up to 3 minutes. Output differs slightly between runs, so read what is on screen.

- Challenge trace: for at least three iterations read Action (tool + arguments) → Observation →
  next decision. Show the check sending the agent back to search again.
- Final answer: Confirmed quotes with `[file / SECTION]` against "Not in the cafe documents".
  Cats are never mentioned in the documents; the related rules are for dogs (terrace) and
  assistance animals. In the saved challenge run those rules were **not** retrieved; say so.
- One-shot vs ReAct: show `outputs/partC_challenge_oneshot.txt`. One search, and the answer invents
  "does not have an outdoor seating area". The loop decides again after each result.
- Limitation and fix: results depend on the words the small model searches for. Fix with query
  rewriting or hybrid search, a re-ranker, and a larger model.

## Close (20 s)
`uv run pytest` → 36 passed. Everything is reproducible from `A3/README.md`.
