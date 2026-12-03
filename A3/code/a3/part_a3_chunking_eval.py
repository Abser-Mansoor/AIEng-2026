"""
A3 Part A, item 5: implement a retrieval improvement and measure its effect.

    uv run python a3/part_a3_chunking_eval.py

Baseline (starter): one vector per file. A hit returns a whole file.
Improvement       : one vector per ALL-CAPS section, with metadata
                    (source, section, chunk_index, topic). A hit returns
                    a short, titled section. See server/indexer.py.

Each test question is labelled with the section(s) that actually contain the
answer. Measured for both indexes at top_k = 3:

  file@1 / file@3   the answering file is ranked 1st / in the top 3
  answer@3          every answering section is inside the returned text
                    (for whole files this is true whenever the file is returned)
  chars@3           characters of context handed to the LLM
  precision         share of those characters that belong to an answering
                    section (how much of the context is actually useful)

A top_k sweep for the section index follows, and a demonstration of the
metadata filter.
"""

from common import OUTPUTS, open_collections, query

# question -> list of (source, section) that hold the answer
EVAL = [
    ("What time do you close on Friday?", [("hours_access.txt", "WHEN WE ARE OPEN")]),
    ("Are you open on Wednesdays?", [("hours_access.txt", "WHEN WE ARE OPEN")]),
    ("Do you have oat milk?", [("allergens.txt", "WITHOUT MILK")]),
    ("Can I bring my dog?", [("faq.txt", "ANIMALS")]),
    ("What is the wifi password?", [("faq.txt", "IS THERE WIRELESS INTERNET?")]),
    ("Where can I park my car?", [("hours_access.txt", "PARKING AND BICYCLES")]),
    ("How much is a flat white?", [("menu_drinks.txt", "ESPRESSO BAR")]),
    ("Which drinks have no caffeine?", [("menu_drinks.txt", "TEA AND OTHER THINGS")]),
    ("What vegan food can I order?", [("allergens.txt", "WITHOUT ANIMAL PRODUCTS")]),
    ("Is the almond croissant safe for a nut allergy?", [("allergens.txt", "NUTS")]),
    ("Are pastries cheaper late in the day?", [("menu_food.txt", "PASTRY CASE")]),
    ("Can I book a table for six people?", [("faq.txt", "DO YOU TAKE RESERVATIONS?")]),
    ("Do you accept credit cards?", [("faq.txt", "PAYMENT")]),
    ("Who owns the cafe?", [("story.txt", "THE OWNER")]),
    ("What should staff do before opening?", [("staff_handbook.txt", "OPENING")]),
    # multi-part questions: the answer spans two files
    ("Can I bring my dog, and is there vegan food?",
     [("faq.txt", "ANIMALS"), ("allergens.txt", "WITHOUT ANIMAL PRODUCTS")]),
    ("Is there wifi and what time do you close on Saturday?",
     [("faq.txt", "IS THERE WIRELESS INTERNET?"), ("hours_access.txt", "WHEN WE ARE OPEN")]),
    ("Do you have gluten free bread and where are you located?",
     [("allergens.txt", "WITHOUT WHEAT"), ("hours_access.txt", "WHERE WE ARE")]),
]


def section_text(sections, source: str, section: str) -> str:
    got = sections.get(where={"$and": [{"source": source}, {"section": section}]})
    return got["documents"][0].removeprefix("passage: ").split("\n", 2)[-1].strip()


def main() -> None:
    documents, sections = open_collections()
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    K = 3
    totals = {"base": dict(f1=0, f3=0, a3=0, chars=0, prec=0.0),
              "sect": dict(f1=0, f3=0, a3=0, chars=0, prec=0.0)}

    out(f"{'question':<56} {'baseline (whole files)':<32} {'sections':<32}")
    for q, gold in EVAL:
        gold_files = {s for s, _ in gold}
        gold_bodies = [section_text(sections, s, h) for s, h in gold]

        b = query(documents, q, K)
        s = query(sections, q, K)

        for key, hits, files in (
            ("base", b, [h["id"] for h in b]),
            ("sect", s, [h["meta"]["source"] for h in s]),
        ):
            text = "\n".join(h["text"] for h in hits)
            t = totals[key]
            t["f1"] += files[0] in gold_files
            t["f3"] += gold_files <= set(files)
            t["a3"] += all(body in text for body in gold_bodies)
            t["chars"] += len(text)
            # Useful characters: answering sections that were actually returned.
            useful = sum(len(body) for body in gold_bodies if body in text)
            t["prec"] += useful / len(text)

        b_desc = ", ".join(h["id"].replace(".txt", "") for h in b)
        s_desc = ", ".join(f"{h['meta']['source'].replace('.txt', '')}/{h['meta']['section'][:10]}"
                           for h in s[:2])
        out(f"{q[:55]:<56} {b_desc[:31]:<32} {s_desc[:60]}")

    n = len(EVAL)
    out("\n" + "=" * 78)
    out(f"Results over {n} labelled questions, top_k={K}")
    out("=" * 78)
    out(f"{'metric':<34}{'baseline: whole files':>22}{'improved: sections':>22}")
    for label, key, fmt in (
        ("answering file ranked 1st", "f1", "count"),
        ("all answering files in top 3", "f3", "count"),
        ("all answering text in context", "a3", "count"),
        ("avg context characters", "chars", "avg"),
        ("avg precision of context", "prec", "pct"),
    ):
        vals = []
        for k in ("base", "sect"):
            v = totals[k][key]
            vals.append(f"{v}/{n}" if fmt == "count" else
                        f"{v / n:.0f}" if fmt == "avg" else f"{100 * v / n:.1f}%")
        out(f"{label:<34}{vals[0]:>22}{vals[1]:>22}")

    # -------------------------------------------------------------------------
    # Changing the number of retrieved results (top_k) on the section index
    # -------------------------------------------------------------------------
    out("\nSection index, effect of top_k:")
    out(f"{'top_k':>6}{'all answering sections retrieved':>36}{'avg chars':>12}")
    for k in (1, 2, 3, 5, 8):
        found = chars = 0
        for q, gold in EVAL:
            hits = query(sections, q, k)
            got = {(h["meta"]["source"], h["meta"]["section"]) for h in hits}
            found += set(gold) <= got
            chars += sum(len(h["text"]) for h in hits)
        out(f"{k:>6}{found:>30}/{n:<5}{chars / n:>12.0f}")

    # -------------------------------------------------------------------------
    # Metadata filter: restrict the search to one file
    # -------------------------------------------------------------------------
    for q in ("Which items contain milk?", "Which dishes have eggs in them?"):
        out(f"\nMetadata filter demo: \"{q}\"")
        for where in (None, {"topic": "allergy"}):
            r = sections.query(query_texts=["query: " + q], n_results=3, where=where)
            got = [f"{m['source']}/{m['section']}" for m in r["metadatas"][0]]
            out(f"   where={where}: {got}")

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "partA_chunking_eval.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
