# Assignment 3 — Knowledge Assistant Bot for "The Wandering Kettle"

Vector search (ChromaDB) → MCP server/client → LLM-enabled RAG → iterative ReAct agent.
Built on the starter project [t-ishii66/mcp-rag-from-scratch](https://github.com/t-ishii66/mcp-rag-from-scratch)
(commit `8d5093b`).

```
A3/
├── README.md              this file: setup, how to run each part
├── assignment-03.pdf      the brief (course material, not committed)
├── code/                  runnable project (starter + A3 work)
│   ├── src/server/        MCP server (main.py) + indexer (indexer.py)      [modified]
│   ├── src/client/        starter's interactive MCP client                 [unchanged]
│   ├── steps/01-04_*.py   starter walkthrough steps                         [unchanged]
│   ├── a3/                all A3 scripts (Parts A–D)                        [new]
│   ├── tests/             starter tests + test_a3_*.py                      [extended]
│   └── data/documents/    the 7 café documents                              [unchanged]
├── outputs/               every terminal log / trace referenced in the report
├── report/                report and evidence appendix (DOCX + PDF) and their source
└── demo/                  video demo script (what to run and say, per item)
```

## What was changed relative to the starter

| File | Change | Part |
|---|---|---|
| `src/server/indexer.py` | `split_into_sections()` + `index_sections()`: section-level chunks with metadata (`source`, `section`, `chunk_index`, `topic`) in a 2nd collection `sections` | A5 |
| `src/server/main.py` | New MCP tool `search_sections(query, top_k=3, source="")` with a metadata filter; `search` no longer leaks the E5 `passage:` prefix | A5, B |
| `a3/part_a1_questions.py` | 9 test questions, top-3 files + distances, relevance verdicts | A3 |
| `a3/part_a2_semantic_vs_keyword.py` | semantic vs exact/overlap keyword search | A4 |
| `a3/part_a3_chunking_eval.py` | labelled evaluation: whole files vs sections, top_k sweep, metadata filter | A5 |
| `a3/wire_tap.py` | transparent stdio proxy that records every JSON-RPC line between client and server | B, C, D |
| `a3/part_b_trace.py` | SDK client ↔ server: handshake, discovery, a traced `tools/call`, an error call | B |
| `a3/llm.py` | Ollama wrapper: `chat()`, structured-output `select()` / `find_details()`, MCP → function-calling schema conversion | C, D |
| `a3/part_c_rag.py` | question → LLM tool decision → MCP call → context → answer, plus grounding safeguards | C |
| `a3/react_agent.py` | the hand-written ReAct loop: validation, history, limits, coverage check, safe stop, extractive final answer | D |
| `a3/part_d_react_agent.py` | live demos: challenge request, simple question, fault injection | D |
| `tests/test_a3_*.py` | chunking/tool tests and ReAct loop tests with a scripted LLM | A, D |
| `pyproject.toml`, `.python-version` | readme path fixed; Python pinned to 3.12 (system interpreter) | setup |

## Setup (Linux, no Docker)

```bash
cd A3/code

# 1. uv (the starter's package manager). Any of: pipx install uv / pip install uv in a venv
python3 -m venv ../.tools && ../.tools/bin/pip install uv && export PATH=$PWD/../.tools/bin:$PATH

# 2. Python dependencies, pinned by uv.lock (CPU build of torch)
uv sync

# 3. Build both ChromaDB collections (whole files + sections). First run downloads
#    the embedding model intfloat/multilingual-e5-small (~470 MB).
uv run python -m server.indexer

# 4. Ollama + model (Parts C and D only)
#    install from https://ollama.com/download, then:
ollama serve &            # if it is not already running as a service
ollama pull qwen3:1.7b     # Part C
ollama pull qwen2.5:3b     # Part D agent
```

The starter's Docker route (`docker compose up -d`, then `docker compose exec app uv run ...`) still
works unchanged with the same commands below.

**Hardware note.** Nothing in this assignment is trained: the embedding model and the LLM are both
used pre-trained, for inference only, so no Colab run was needed. For inference, the GTX 750 Ti
(2 GB, compute capability 5.0) was tested with Ollama: putting all layers on the GPU runs out of
memory, and Ollama's automatic 80 % CPU / 20 % GPU split gave no speed-up (14.3 vs 14.6 tokens/s
generation, prompt processing 24 vs 51 tokens/s). The LLM is therefore pinned to the CPU
(`num_gpu=0` in `a3/llm.py`; override with `OLLAMA_NUM_GPU`).

## Running each part

All commands from `A3/code`. Logs are written to `A3/outputs/`.

| Part | Command | Output |
|---|---|---|
| A1 run the vector DB example | `uv run python steps/01_chromadb.py` | `partA_01_chromadb.txt` |
| A3 test questions | `uv run python a3/part_a1_questions.py` | `partA_questions.txt` |
| A4 semantic vs keyword | `uv run python a3/part_a2_semantic_vs_keyword.py` | `partA_semantic_vs_keyword.txt` |
| A5 improvement + comparison | `uv run python a3/part_a3_chunking_eval.py` | `partA_chunking_eval.txt` |
| B6 raw JSON-RPC | `uv run python steps/02_mcp_raw.py` | `partB_02_mcp_raw.txt` |
| B8 MCP SDK | `uv run python steps/03_mcp_sdk.py` | `partB_03_mcp_sdk.txt` |
| B9–10 traced tool call | `uv run python a3/part_b_trace.py` | `partB_trace.txt`, `partB_wire.jsonl` |
| C12 starter RAG step | `uv run python steps/04_rag.py` | — |
| C13–15 RAG questions | `uv run python a3/part_c_rag.py` (or `... "your question"`) | `partC_rag_full.txt/.json`, `partC_wire_full.jsonl` |
| D ReAct agent | `uv run python a3/part_d_react_agent.py all` (or `challenge`, `simple`, `faults`, `"your question"`) | `partD_<demo>.txt/.json`, `partD_<demo>_wire.jsonl` |
| Interactive client (starter) | `uv run python -m client.main` | — |
| Tests (no LLM needed) | `uv run pytest` | 36 tests (`tests.txt`) |

Environment variables: `OLLAMA_MODEL` (default `qwen3:1.7b` for Part C, `qwen2.5:3b` for Part D), `AGENT_THINK=1` (thinking channel, qwen3 only), `OLLAMA_HOST`, `OLLAMA_NUM_GPU`
(default `0`), `RAG_CHROMA_PATH`, `RAG_DEBUG=1` (server debug log on stderr).

## How the Part D agent answers

The LLM chooses each search and says when it is done. It does not write the final answer: for each
retrieved section it only picks the lines relevant to each part of the question, and the application
quotes those sections with `[file / SECTION]`. If a part has no support, or a named thing (such as
"cat") is mentioned nowhere, the agent is sent back once to search again, and the gap is reported.
Model output varies between runs even with a fixed seed, so a new run will not match the saved logs
line for line. Earlier attempts are kept in `outputs/earlier_attempts/`.

The report is rebuilt with `cd report && python build_report.py` (needs `python-docx` and LibreOffice).
