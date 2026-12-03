# Demo script (short)

Quoted lines are what to say. Numbers in brackets are the brief's items.

## Before recording

```bash
# terminal 1: leave running
OLLAMA_MODELS=$HOME/.local/ollama/models ~/.local/ollama/bin/ollama serve

# terminal 2
cd /mnt/games2/abseruni/AI_Eng_A1/A3/code
export PATH=$PWD/../.tools/bin:$PATH
uv run python -m server.indexer
```

The LLM runs on the CPU, so pause the recording or cut the waits in Parts C and D.

## Intro

"This is a question-answering assistant for a fictional café, built in four layers: vector search,
MCP, LLM with RAG, and a ReAct agent."

## Part A: retrieval

**[1]** `uv run python steps/01_chromadb.py`
"Seven files become seven 384-dimension vectors. Queries match by meaning."

**[2]** Open `src/server/indexer.py`, then `src/server/main.py`.
"Text files are loaded, embedded with multilingual-e5-small, stored in ChromaDB with metadata, and
searched by cosine distance between the query vector and the stored vectors."

**[3]** `uv run python a3/part_a1_questions.py`
"For each question: the top three files, distances and my verdict. Eight of nine rank the right file
first, and all nine have it in the top three. The miss is the vegan question: the food menu outranks
the allergy file."

**[4]** `uv run python a3/part_a2_semantic_vs_keyword.py`
"The embedding model turns text into meaning vectors. The vector database stores them. Similarity
search finds the closest, and top-K sets how many come back. 'Are pets allowed?' has no exact keyword
match, because the FAQ says 'dogs' and 'animals', but semantic search finds it."

**[5]** `uv run python a3/part_a3_chunking_eval.py`
"My improvement is section chunks with metadata. The answering file ranks first 18 of 18 times, up
from 16, with about a quarter of the context. The trade-off: multi-part questions need a larger top-K."

## Part B: MCP

**[6, 7]** `uv run python steps/02_mcp_raw.py`
"`initialize` exchanges versions and capabilities, then the client sends an `initialized`
notification. `tools/list` discovers tools and their input schemas. `tools/call` runs one by name with
arguments. Each message is a line of JSON over stdin and stdout."

**[8, 9]** `uv run python steps/03_mcp_sdk.py`
"The server is `src/server/main.py`; the client starts it as a child process. Its tools include
`search`, `search_sections`, which I added, `list_documents` and `get_document`."

**[10]** `uv run python a3/part_b_trace.py`
"Follow request id 3: the client calls `search_sections` with 'Can I bring my dog?', the server queries
ChromaDB, and the response with the same id returns the ANIMALS section."

**[11]** "MCP standardises how a client discovers and calls a tool. It does not search anything: the
search is Python and ChromaDB inside the tool."

## Part C: LLM and RAG

**[12]** `uv run python steps/04_rag.py`

**[13, 14]** `uv run python a3/part_c_rag.py`
"The user asks, the LLM decides on a tool, the application makes the MCP call, the retrieved text goes
back to the LLM, and the LLM answers. Of six topic questions, three were correct, two partly and one
wrong." (These counts are from the saved run, `outputs/partC_rag_full.txt`. Read what is on screen.)

**[15]** Point at the student discount or alcohol question.
"The documents don't answer this. The starter prompt invented a policy; my grounded prompt did not. The
application also forces a search if the LLM skips the tool."

## Part D: ReAct agent

**[16–19]** Open `a3/react_agent.py`.
"I wrote the loop myself. The LLM chooses an action, the application executes it, and the result goes
into the history. It limits iterations and handles bad tool names, bad arguments and tool errors."

**Several calls** `uv run python a3/part_d_react_agent.py challenge`
Read three iterations: tool, arguments, result, next decision.

**[20]** On the final answer:
"Each confirmed point is quoted with its source, and gaps are listed. The model picks the relevant
sections and the code quotes them, so it cannot invent a policy."
In the saved run the dog and terrace rule was missed and extra sections were quoted. If the same
happens, say so.

**One call, then stop** `uv run python a3/part_d_react_agent.py simple`

**Error handling** `uv run python a3/part_d_react_agent.py faults`

**One-shot vs ReAct** Show `outputs/partC_challenge_oneshot.txt`.
"One-shot searches once and answers, and here it invented that there is no outdoor seating. ReAct
repeats: the reasoning is the LLM's choice, the action is the MCP call, and the observation is the
result it reads before choosing again."

**Limitation** "Results depend on the words the small model searches for. I would add query rewriting,
hybrid search and a re-ranker, or use a larger model."

## Close

`uv run pytest`: "36 tests pass."
