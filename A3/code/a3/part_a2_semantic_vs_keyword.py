"""
A3 Part A, item 4: where semantic search beats exact keyword matching.

    uv run python a3/part_a2_semantic_vs_keyword.py

Two keyword baselines are run over the same section chunks as the vector
search:

  exact   : a section matches only if it contains every content word of the
            question (what a naive "find" / SQL LIKE search does)
  overlap : sections ranked by how many content words they share with the
            question (a bag-of-words ranking with no notion of meaning)

The questions are phrased the way a customer would ask, not with the words
the cafe documents happen to use.
"""

import re

from common import OUTPUTS, open_collections, query
from server.config import CONFIG
from server.indexer import load_text_files, split_into_sections

STOPWORDS = set("""a an and are at be because by can do does for from have how i if in
is it me my of on or so the there to want we what when where which who will with you
your something somewhere any anything""".split())

# question, the section that actually answers it (source/section)
QUESTIONS = [
    ("I want something warm to drink because it is freezing outside",
     "menu_drinks.txt / TEA AND OTHER THINGS"),
    ("Is there somewhere to plug in my laptop?", "faq.txt / POWER OUTLETS"),
    ("Can I pay with my phone?", "faq.txt / PAYMENT"),
    ("Are pets allowed?", "faq.txt / ANIMALS"),
    ("Is anything suitable for someone with coeliac disease?", "allergens.txt / WITHOUT WHEAT"),
]


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS}


def main() -> None:
    _, sections = open_collections()
    chunks = [c for f in load_text_files(CONFIG["documents_path"])
              for c in split_into_sections(f["filename"], f["content"])]

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    for q, answer in QUESTIONS:
        qw = words(q)
        exact = [c for c in chunks if qw <= words(c["text"])]
        scored = sorted(chunks, key=lambda c: len(qw & words(c["text"])), reverse=True)
        best_kw = scored[0]
        shared = sorted(qw & words(best_kw["text"]))
        sem = query(sections, q, top_k=1)[0]
        sem_label = f"{sem['meta']['source']} / {sem['meta']['section']}"
        kw_label = f"{best_kw['metadata']['source']} / {best_kw['metadata']['section']}"

        out(f"\nQ: {q}")
        out(f"   content words      : {sorted(qw)}")
        out(f"   answer lives in    : {answer}")
        out(f"   exact keyword match: {len(exact)} section(s)")
        out(f"   keyword overlap #1 : {kw_label}  shared={shared}"
            f"  {'OK' if kw_label == answer else 'WRONG'}")
        out(f"   semantic search #1 : {sem_label}  distance={sem['distance']:.3f}"
            f"  {'OK' if sem_label == answer else 'WRONG'}")

    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "partA_semantic_vs_keyword.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
