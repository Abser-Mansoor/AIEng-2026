"""
Builds A3/report/A3_report.docx (and the PDF via LibreOffice) from the text
below and from excerpts of the real logs in A3/outputs/.

    ../.tools/bin/python build_report.py
"""

import json
import re
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
OUT = HERE.parent / "outputs"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.6))
sec.top_margin = sec.bottom_margin = Cm(1.4)

styles = doc.styles
styles["Normal"].font.name = "Calibri"
styles["Normal"].font.size = Pt(10)
styles["Normal"].paragraph_format.space_after = Pt(2)
styles["Normal"].paragraph_format.line_spacing = 1.0
for name, size, color in (("Heading 1", 12, "1F3864"), ("Heading 2", 10.5, "2E5597")):
    st = styles[name]
    st.font.name, st.font.size, st.font.bold = "Calibri", Pt(size), True
    st.font.color.rgb = RGBColor.from_string(color)
    st.paragraph_format.space_before = Pt(5 if name == "Heading 1" else 3)
    st.paragraph_format.space_after = Pt(1)
    st.paragraph_format.keep_with_next = True
    rpr = st.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(a), "Calibri")


def shade(element, fill: str) -> None:
    pr = element.get_or_add_pPr() if hasattr(element, "get_or_add_pPr") else element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


def rich(p, text: str) -> None:
    """Add text with **bold** and `code` spans."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|(?<![\w*])\*[A-Za-z][^*`]*\*(?![\w*]))", text):
        if part.startswith("**"):
            p.add_run(part[2:-2]).bold = True
        elif part.startswith("`"):
            r = p.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            p.add_run(part[1:-1]).italic = True
        elif part:
            p.add_run(part)


def para(text: str, style: str | None = None):
    p = doc.add_paragraph(style=style)
    rich(p, text)
    return p


def bullet(text: str):
    p = para(text, "List Bullet")
    p.paragraph_format.space_after = Pt(1)
    return p


def h1(t):
    doc.add_heading(t, level=1)


def h2(t):
    doc.add_heading(t, level=2)


def terminal(text: str, caption: str | None = None, size: float = 7.5) -> None:
    """A shaded monospace block, as real terminal output."""
    if caption:
        c = doc.add_paragraph()
        r = c.add_run(caption)
        r.italic, r.font.size = True, Pt(8.5)
        c.paragraph_format.space_after = Pt(1)
        c.paragraph_format.keep_with_next = True
    lines = text.rstrip("\n").split("\n")
    for i, line in enumerate(lines):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_after = pf.space_before = Pt(0)
        pf.line_spacing = 1.0
        pf.keep_together = True
        if i < len(lines) - 1:
            pf.keep_with_next = len(lines) < 30
        r = p.add_run(line if line else " ")
        r.font.name, r.font.size = "Consolas", Pt(size)
        shade(p._p, "F2F2F2")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def table(rows: list[list[str]], widths: list[float], header=True, size=9.0) -> None:
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # LibreOffice/Word lay out from the grid columns, so set those as well.
    for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 567)))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            rich(p, val)
            for r in p.runs:
                r.font.size = Pt(size)
                if header and i == 0:
                    r.bold = True
            if header and i == 0:
                shade(cell._tc, "D9E2F3")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def read(name: str) -> str:
    return (OUT / name).read_text(encoding="utf-8")


def grab(name: str, start: str, end: str | None = None, include_end=False) -> str:
    """The lines of an output file from the first line containing `start` up to `end`."""
    text = read(name)
    i = text.index(start)
    i = text.rfind("\n", 0, i) + 1
    if end is None:
        return text[i:]
    j = text.index(end, i + len(start))
    if include_end:
        j = text.find("\n", j)
    return text[i:j]


# Content is added by the part_* functions below, in order.


def short(s: str, n: int) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def intro() -> None:
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Assignment 3 — Knowledge Assistant Bot for “The Wandering Kettle”")
    r.bold, r.font.size = True, Pt(14)
    r.font.color.rgb = RGBColor.from_string("1F3864")
    para("**Architecture** (starter `mcp-rag-from-scratch`, commit `8d5093b`, extended). Client script or ReAct loop ↔ Ollama LLM; "
         "client ↔ MCP server `rag-search-server` (JSON-RPC 2.0 over stdio) ↔ ChromaDB with `multilingual-e5-small` embeddings. "
         "LLM: **qwen3:1.7b** for Part C, **qwen2.5:3b** for Part D, both on CPU. Nothing is trained, so no Colab was needed; a "
         "GTX 750 Ti (2 GB) ran out of memory with the whole model and gave no speed-up with a CPU/GPU split. Setup: `A3/README.md`.")


def part_a() -> None:
    h1("Part A — RAG pipeline")
    para("**Flow (A1–A2).** `steps/01_chromadb.py` ran successfully. *Load:* each `*.txt` file is one record, file name as id. *Embed:* "
         "the collection's embedding function encodes it (384 dimensions; E5 prefixes `passage:` / `query:`). *Store:* "
         "`chromadb.PersistentClient` keeps vectors, text and metadata with an HNSW index. *Search:* `collection.query()` embeds the "
         "question and returns the k nearest records by cosine distance (smaller = closer).")
    para("**Roles (A4).** The *embedding model* maps text to vectors that are close when meanings are close; the *vector database* stores "
         "them and finds neighbours quickly; *similarity search* ranks by cosine distance, not shared words; *top-K* sets how many "
         "results return (more recall, but more noise and context).")
    h2("Test questions (A3), top-3, whole-file index")
    txt = read("partA_questions.txt")
    rows = [["Question", "Top-3 files (distance)", "Assessment"]]
    for block in txt.split("\nQ")[1:]:
        lines = block.strip().split("\n")
        q = lines[0].split(": ", 1)[1]
        files = "; ".join(f"{m[0]} {m[1]}" for l in lines for m in re.findall(r"\[\d\] (\S+)\.txt\s+distance=([\d.]+)", l))
        verdict = next(l for l in lines if "assessment:" in l).split(": ", 1)[1]
        verdict = "relevant, ranked 1st" if "ranked 1st" in verdict else "right file only 2nd/3rd"
        rows.append([q, files, verdict])
    table(rows, [6.0, 8.9, 2.9], size=7.5)
    para("8/9 have the right file first and 9/9 in the top 3. The miss: for vegan food, `menu_food` outranks `allergens`, where the "
         "plant-based list is.")
    para("**Semantic vs keyword.** “Are pets allowed?”: the FAQ says “Dogs … Assistance animals”, never “pets” or “allowed”. Exact keyword "
         "match finds nothing and word overlap picks an unrelated section; semantic search returns `faq.txt / ANIMALS`. Over 5 "
         "paraphrased questions: semantic 4/5, keyword 0/5 (semantic missed “plug in my laptop”).")
    h2("Improvement (A5): section chunks with metadata, plus a metadata filter")
    para("`split_into_sections()` cuts each file at its headings into **35 chunks** tagged `source`, `section`, `topic`, exposed as the "
         "new MCP tool `search_sections(query, top_k=3, source)`. Evaluation on 18 labelled questions:")
    ev = read("partA_chunking_eval.txt")
    res = ev[ev.index("metric"):ev.index("Section index")].strip().split("\n")
    rows = [["Metric (top_k = 3)", "Whole files", "Sections"]]
    for line in res[1:]:
        m = re.match(r"(.+?)\s{2,}(\S+)\s+(\S+)$", line)
        rows.append([m.group(1), m.group(2), m.group(3)])
    table(rows, [8.0, 3.0, 3.0], size=7.5)
    para("Ranking improves and context shrinks about 4×. The cost is recall on two-topic questions (17 → 15/18): three sections may not "
         "cover both. A larger top_k recovers it (k=5: 16/18, k=8: 17/18), as does searching once per topic (Part D).")


def part_b() -> None:
    h1("Part B — MCP")
    para("**Raw JSON-RPC (B6–B7).** The client starts the server as a child process; one JSON object per line. Initialization is "
         "`initialize` (id 1: `protocolVersion`, `capabilities`, `clientInfo`) → server reply (`serverInfo`, capabilities) → "
         "`notifications/initialized` (no id, no reply). `tools/list` is discovery: each tool's name, description and `inputSchema`, "
         "which is what the LLM reads. `tools/call` is invocation: `{name, arguments}` in; `content` blocks and `isError` out, under "
         "the same id.")
    para("**SDK (B8–B9).** `steps/03_mcp_sdk.py` ran. *Server:* `src/server/main.py` (`MCPServer`, `@mcp.tool()`). *Client:* "
         "`ClientSession` over `stdio_client`. *Tools:* `search`, `search_sections` (added), `list_documents`, `get_document`.")
    h2("One traced call (B10), recorded by the proxy a3/wire_tap.py")
    recs = [json.loads(l) for l in read("partB_wire.jsonl").splitlines()]
    call = next(r for r in recs if r["msg"].get("method") == "tools/call")
    resp = next(r for r in recs if r["dir"] == "server->client" and r["msg"].get("id") == call["msg"]["id"])
    req = json.loads(json.dumps(call["msg"]))
    req["params"].pop("_meta", None)
    res = json.loads(json.dumps(resp["msg"]))
    text = res["result"]["content"][0]["text"]
    res["result"]["content"][0]["text"] = text.replace("The Wandering Kettle - Questions We Get Asked\n", "")[:130] + "…"
    res["result"].pop("structuredContent", None)
    terminal("client → server  " + json.dumps(req, ensure_ascii=False) + "\nserver → client  "
             + json.dumps(res, ensure_ascii=False), size=6.8)
    para("The SDK writes the request to the server's stdin; the server validates the arguments, runs the Python function (embed, query "
         "ChromaDB) and wraps the string as `content` with id 3, which resolves the client's await. An unknown tool returns "
         "`isError: true` rather than a protocol failure.")
    para("**MCP vs the tool (B11).** MCP does not search anything. It standardises how a client discovers tools, calls them, matches "
         "replies and moves bytes. The search is ordinary Python plus ChromaDB; swapping in SQL would leave every MCP message unchanged.")


def part_c() -> None:
    h1("Part C — LLM + RAG")
    para("`steps/04_rag.py` ran unchanged. **Sequence (C14):** (1) the user's question reaches the client; (2) LLM call 1 gets it with the "
         "tool schemas from `tools/list` and returns a `tool_calls` proposal; (3) the *application* sends MCP `tools/call`; (4) the "
         "retrieved passages come back; (5) LLM call 2 writes the answer from them (`a3/part_c_rag.py` prints each stage).")
    recs = json.loads(read("partC_rag_full.json"))
    verdicts = ["correct", "partly: oat milk claim not retrieved", "correct, needless hedge",
                "**wrong**: laptops are put away after 6 pm Fri/Sat", "partly: wrong file filter, misses nut warning", "correct"]
    topic = [r for r in recs if r["mode"] == "grounded" and r["question"] not in UNANSWERABLE]
    rows = [["Question", "Tool chosen by the LLM", "Answer (abridged)", "Check"]]
    for r, v in zip(topic, verdicts):
        q = (r.get("arguments") or {}).get("query", "")
        rows.append([r["question"], f"{r['tool']}(\"{short(q, 30)}\")" if r["tool"] else "none → forced", short(r["answer"], 95), v])
    table(rows, [4.4, 3.4, 7.0, 3.0], size=7)
    h2("Unanswerable questions (C15) and safeguards")
    rows = [["Question", "Prompt", "Answer (abridged)"]]
    for r in recs:
        if r["question"] in UNANSWERABLE:
            rows.append([r["question"], r["mode"].replace("grounded", "ground."), short(r["answer"].replace("**", ""), 150)])
    table(rows, [4.4, 1.5, 11.9], size=7)
    para("The starter prompt turned “not mentioned” into policy (fabrication). Safeguards implemented: a system prompt that forbids "
         "outside knowledge, requires citations and gives an exact “not in the documents” sentence; and the application forces retrieval "
         "if the LLM skips the tool. The laptop error shows that grounding does not guarantee a 1.7B model reads the text correctly.")


def part_d() -> None:
    h1("Part D — Iterative ReAct agent")
    para("`a3/react_agent.py` is the loop written directly in Python (no framework). First the LLM splits the request into parts and lists "
         "the particular things named (“cat”). Then each iteration: **Reason** — `chat(messages, tools)` proposes a call or says it is "
         "done. **Act** — the application validates and executes it over MCP; unknown tools, malformed or mistyped arguments, repeats, "
         "`isError`, exceptions and timeouts become `ERROR`/`NOTE` observations. **Observe** — the call and a `role: tool` result are "
         "appended to the history. **Stop** — when it says done, the application checks that every part was searched, has supporting text "
         "and every named thing is mentioned, and sends it back once if not; `MAX_STEPS = 10` ends in a safe message. **Answer** — the "
         "LLM only picks which retrieved sections are relevant and the application quotes them with `[file / SECTION]`, so the answer "
         "cannot contain invented text.")
    h2("Trace of the challenge request (D18)")
    para("“I'm planning to visit the café with my cat. Can I sit outside, what food options are available, and are there any allergy "
         "considerations I should know about?”")
    data = json.loads(read("partD_challenge.json"))
    rows = [["#", "Action: tool(arguments)", "Result: sections returned", "Next decision"]]
    for e in data["trace"]:
        if e["actions"]:
            a = e["actions"][0]
            act = f"{a['tool']}(query=\"{a['arguments'].get('query')}\")"
            found = re.findall(r"source: (\S+)\.txt \| section: (.*?) \(", a["observation"])
            obs = "; ".join(f"{f}/{h}" for f, h in found)
            nxt = data["trace"][e["step"]]
            nd = "search again" if nxt["actions"] else "say done"
        else:
            act, obs = "none: “done”", "—"
            nd = ("check fails: nothing answers “sit outside”, “cat” unmentioned → search again"
                  if e["decision"].startswith("not covered") else "check done → final answer")
        rows.append([str(e["step"]), act, obs, nd])
    table(rows, [0.6, 4.6, 8.2, 4.4], size=7)
    missing = data["answer"][data["answer"].index("Not in the cafe documents:"):]
    heads = list(dict.fromkeys(re.findall(r"\[([^\]]+)\]$", data["answer"], flags=re.M)))
    para(f"**Final answer** ({data['seconds']:.0f} s). *Confirmed* quotes: " + ", ".join(h.replace(".txt", "") for h in heads) + ".")
    terminal(missing, size=6.8)
    para("Food and allergy information is complete. The seating part is reported as unanswered instead of guessed, but the run **missed** "
         "the related ANIMALS section (dogs on the terrace, assistance animals anywhere; cats are never mentioned) because “outdoor "
         "seating” did not retrieve it. It also quotes two irrelevant sections (children, reservations).")
    simple, faults = json.loads(read("partD_simple.json")), json.loads(read("partD_faults.json"))
    h2("More than one call, stopping, error handling (D16–D19)")
    bullet(f"**Stops early:** “What time do you close on Sunday?” — one search, {simple['steps']} iterations, quotes “Sunday: 9:00 to 17:00”.")
    bullet(f"**Fault injection** on the real LLM's first two calls: `lookup_cafe_info` (invalid tool) and broken JSON were rejected without "
           f"reaching the server. It recovered, was sent back for “cat”, searched it and finished in {faults['steps']} iterations, quoting "
           "the terrace and assistance-animal rules and listing “cat” as not mentioned.")
    bullet("Tool errors, exceptions, repeats and the step limit are covered by scripted-LLM tests (36 project tests pass).")
    one = json.loads(read("partC_challenge_oneshot.json"))[0]
    para("**One-shot vs ReAct.** Part C decides once and must answer from that single result. For the same request it searched only the "
         "directions file and answered that the café “does not have an outdoor seating area” (**invented**) and that there is no allergy "
         "information (false). The loop decides again after each observation. *Reasoning* happens in the LLM call, the *action* is the "
         "MCP `tools/call` the application runs, the *observation* is the result added to history.")
    h2("Limitations and how to address them")
    para("**A small local model is the weak link and outcomes depend on its search words.** Earlier attempts (`outputs/earlier_attempts/`): "
         "qwen3:1.7b made parallel calls and invented facts, later copied the answer template; qwen3:4b was grounded but took 19–73 "
         "minutes. This led to one action per turn, the coverage check and extractive answers. Still open: retrieval is query-sensitive "
         "(missed ANIMALS), irrelevant sections slip through (one run quoted staff shift rules to a customer), and runs differ despite a "
         "fixed seed. **Fixes:** several query rewrites including the category (“cat” → “pets, animals”) or hybrid search; a cross-encoder "
         "re-ranker instead of LLM selection; a metadata filter hiding the staff handbook from customers; a larger model on a GPU.")


UNANSWERABLE = ["Do you offer a student discount?", "Do you serve beer or wine in the evening?"]


def save(name: str) -> None:
    docx = HERE / name
    doc.save(docx)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(HERE), str(docx)],
                   check=True, capture_output=True)
    print("wrote", docx.with_suffix(".pdf"))


def appendix() -> None:
    h1("Evidence appendix — terminal output")
    for title, name in [("Part D: challenge run", "partD_challenge.txt"), ("Part D: stop-early run", "partD_simple.txt"),
                        ("Part D: fault-injection run", "partD_faults.txt"), ("Part C: one question, five stages", "partC_rag_single.txt")]:
        h2(f"{title} (outputs/{name})")
        lines = [short(l, 230) if len(l) > 230 else l for l in read(name).split("\n") if l.strip()]
        terminal("\n".join(lines), size=6.5)
    h2("Tests (outputs/tests.txt)")
    terminal(read("tests.txt").strip(), size=6.5)


def main() -> None:
    intro()
    part_a()
    part_b()
    part_c()
    part_d()
    save("A3_report.docx")
    body = doc.element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)
    appendix()
    save("A3_evidence_appendix.docx")


if __name__ == "__main__":
    main()
