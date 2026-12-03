"""
A3 Part A, item 3: test retrieval with several questions and judge relevance.

    uv run python a3/part_a1_questions.py

For each question it prints the top 3 files from the starter's whole-file
index (the same collection the MCP `search` tool uses), with cosine distance,
and whether the file that actually holds the answer was ranked first. It then
prints the best-matching section from the section index so the retrieved
*text* is visible, not only a file name.
"""

from common import OUTPUTS, open_collections, query

# question, the file that really answers it, why (for the relevance judgement)
QUESTIONS = [
    ("What time do you close on Friday?", "hours_access.txt", "opening hours table"),
    ("Do you have oat milk?", "allergens.txt", "WITHOUT MILK section"),
    ("Can I bring my dog?", "faq.txt", "ANIMALS section"),
    ("Is there wifi, and where can I charge my laptop?", "faq.txt", "wireless + power outlets"),
    ("What vegan food can I order?", "allergens.txt", "WITHOUT ANIMAL PRODUCTS"),
    ("How much is a flat white?", "menu_drinks.txt", "espresso bar prices"),
    ("Who started the cafe and when?", "story.txt", "THE OWNER"),
    ("How do I walk there from the station?", "hours_access.txt", "GETTING HERE"),
    ("犬を連れて行ってもいいですか？", "faq.txt", "Japanese: 'may I bring a dog?'"),
]


def main() -> None:
    documents, sections = open_collections()
    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    top1_hits = top3_hits = 0
    for n, (q, expected, why) in enumerate(QUESTIONS, 1):
        hits = query(documents, q, top_k=3)
        ranked = [h["id"] for h in hits]
        top1 = ranked[0] == expected
        top1_hits += top1
        top3_hits += expected in ranked

        out(f"\nQ{n}: {q}")
        out(f"    expected source: {expected} ({why})")
        for rank, h in enumerate(hits, 1):
            mark = "  <-- answer is here" if h["id"] == expected else ""
            out(f"    [{rank}] {h['id']:<20} distance={h['distance']:.3f}{mark}")
        verdict = "RELEVANT (correct file ranked 1st)" if top1 else (
            "PARTLY RELEVANT (correct file in top 3)" if expected in ranked else "NOT RELEVANT")
        out(f"    assessment: {verdict}")

        best = query(sections, q, top_k=1)[0]
        body = " ".join(best["text"].split("\n", 2)[-1].split())
        out(f"    best section : {best['meta']['source']} / {best['meta']['section']} "
            f"(distance={best['distance']:.3f})")
        out(f"    text         : {body[:220]}{'...' if len(body) > 220 else ''}")

    out(f"\nSummary: correct file ranked 1st for {top1_hits}/{len(QUESTIONS)} questions, "
        f"in top 3 for {top3_hits}/{len(QUESTIONS)}.")

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "partA_questions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
