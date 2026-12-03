"""
The indexer

Reads the text files and stores them in ChromaDB, one document per file.
Uses the multilingual embedding model intfloat/multilingual-e5-small.
"""

import os

# Silence the sentence-transformers progress bars.
os.environ["TQDM_DISABLE"] = "1"

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
from server.config import CONFIG

# E5 expects a marker on stored documents.
EMBEDDING_FUNCTION = SentenceTransformerEmbeddingFunction(
    model_name=CONFIG["embedding_model"]
)
E5_DOCUMENT_PREFIX = "passage: "


def load_text_files(documents_path: Path) -> list[dict]:
    """
    Read every .txt file in the given folder.

    Returns:
        [{"filename": "xxx.txt", "content": "..."}, ...]
    """
    files = []

    for txt_file in documents_path.glob("*.txt"):
        content = txt_file.read_text(encoding="utf-8")
        files.append({
            "filename": txt_file.name,
            "content": content,
        })
        print(f"  read: {txt_file.name} ({len(content)} chars)")

    return files


def index_documents(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "documents",
) -> int:
    """
    Index the text files into ChromaDB, one document per file.

    Args:
        documents_path: folder holding the .txt files
        chroma_path: where ChromaDB stores its data
        collection_name: name of the collection

    Returns:
        How many documents were indexed.
    """
    print("=== Indexing ===")
    print(f"Documents: {documents_path}")
    print(f"ChromaDB:  {chroma_path}")

    # 1. Read the files
    print("\n[1] Reading the text files")
    files = load_text_files(documents_path)
    print(f"  -> {len(files)} files read")

    if not files:
        print("Warning: no text files found")
        return 0

    # 2. Open ChromaDB in persistent mode
    print("\n[2] Opening ChromaDB")
    client = chromadb.PersistentClient(path=str(chroma_path))

    # Drop any existing collection and start over. Adding an id that already
    # exists does not overwrite it, so rebuilding in place would not work.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(collection_name)
        print(f"  dropped the existing collection '{collection_name}'")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION
    )
    print(f"  created collection '{collection_name}'")
    print(f"  embedding model: {CONFIG['embedding_model']}")

    # 3. Store the files. One file is one document, and its name is its id.
    print("\n[3] Indexing")

    collection.add(
        ids=[f["filename"] for f in files],
        documents=[f'{E5_DOCUMENT_PREFIX}{f["content"]}' for f in files],
        metadatas=[{"source": f["filename"]} for f in files],
    )
    for f in files:
        print(f"  {f['filename']}: {len(f['content'])} chars")

    print(f"\n=== Done: {len(files)} documents indexed ===")
    return len(files)


# =============================================================================
# A3 Part A improvement: section-level chunks with metadata
#
# The baseline above stores one whole file per vector, so a search for
# "Friday closing time" returns the entire hours file (opening times, the
# address, parking, ...). The café files are written as short sections under
# ALL-CAPS headings, which makes those headings a natural chunk boundary.
# Each chunk keeps metadata (source file, section heading, position, topic)
# so results can be cited precisely and filtered by file.
# =============================================================================

# A coarse topic per file, stored as metadata. It lets a caller restrict a
# search (e.g. only allergy material) without relying on the embedding alone.
TOPICS = {
    "allergens.txt": "allergy",
    "faq.txt": "policy",
    "hours_access.txt": "hours_location",
    "menu_drinks.txt": "menu",
    "menu_food.txt": "menu",
    "staff_handbook.txt": "staff",
    "story.txt": "history",
}


def is_heading(line: str) -> bool:
    """A heading in these files is a short line written entirely in capitals."""
    text = line.strip()
    return bool(text) and text == text.upper() and any(c.isalpha() for c in text) and len(text) < 40


def split_into_sections(filename: str, content: str) -> list[dict]:
    """
    Split one file into sections at its ALL-CAPS headings.

    The first line of every file is its title ("The Wandering Kettle - Drink
    Menu"). It is repeated at the top of each chunk so that a chunk read on
    its own still says which document it came from.

    Returns:
        [{"id": "faq.txt#5", "text": "...", "metadata": {...}}, ...]
    """
    # The title is the first non-empty line (faq.txt starts with a blank line).
    lines = content.strip().splitlines()
    title = lines[0].strip() if lines else filename

    sections: list[tuple[str, list[str]]] = []
    heading, body = "INTRODUCTION", []
    for line in lines[1:]:
        if is_heading(line):
            if any(b.strip() for b in body):
                sections.append((heading, body))
            heading, body = line.strip(), []
        else:
            body.append(line)
    if any(b.strip() for b in body):
        sections.append((heading, body))

    chunks = []
    for i, (heading, body) in enumerate(sections):
        text = f"{title}\n{heading}\n" + "\n".join(body).strip()
        chunks.append({
            "id": f"{filename}#{i}",
            "text": text,
            "metadata": {
                "source": filename,
                "section": heading,
                "chunk_index": i,
                "topic": TOPICS.get(filename, "other"),
            },
        })
    return chunks


def index_sections(
    documents_path: Path,
    chroma_path: Path,
    collection_name: str = "sections",
) -> int:
    """
    Index every file as section-level chunks, each with metadata.

    Returns:
        How many chunks were indexed.
    """
    print(f"\n=== Indexing sections into '{collection_name}' ===")
    files = load_text_files(documents_path)
    chunks = [c for f in files for c in split_into_sections(f["filename"], f["content"])]
    if not chunks:
        return 0

    client = chromadb.PersistentClient(path=str(chroma_path))
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)
    collection = client.create_collection(
        name=collection_name,
        embedding_function=EMBEDDING_FUNCTION,
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[E5_DOCUMENT_PREFIX + c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"=== Done: {len(chunks)} sections from {len(files)} files ===")
    return len(chunks)


def main() -> None:
    """Entry point for the rag-index command."""
    index_documents(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
    )
    index_sections(
        documents_path=CONFIG["documents_path"],
        chroma_path=CONFIG["chroma_path"],
    )


# When run directly
if __name__ == "__main__":
    main()
