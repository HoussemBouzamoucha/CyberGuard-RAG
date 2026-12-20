"""Print the intermediate results of the pipeline (for checks and screenshots).

Usage (from the project folder):
    python scripts/show_steps.py documents        # loaded PDFs
    python scripts/show_steps.py text             # a page before / after cleaning
    python scripts/show_steps.py text --doc firewall-policy --page 4
    python scripts/show_steps.py chunks           # 2 real chunks with metadata
    python scripts/show_steps.py index            # vectors indexed, dimension
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyberguard_rag.paths import CHUNKS_DIR, CORPUS_DIR  # noqa: E402
from cyberguard_rag.settings import CHROMA_DIR, CHUNKING_STRATEGY, EMBEDDING_MODEL  # noqa: E402
from cyberguard_rag.strategies import STRATEGY_FILES  # noqa: E402


def title(text: str) -> None:
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def show_documents() -> None:
    import pymupdf

    pdfs = sorted(CORPUS_DIR.rglob("*.pdf"))
    title(f"Loaded documents ({len(pdfs)} PDFs from data/raw/corpus)")
    total = 0
    for pdf in pdfs:
        with pymupdf.open(pdf) as doc:
            pages = len(doc)
        total += pages
        relative = pdf.relative_to(CORPUS_DIR)
        print(f"  {relative.parts[0]:20s} {relative.name:45s} {pages:3d} pages")
    print(f"\n  Total: {len(pdfs)} documents, {total} pages")


def show_text(doc_name: str, page_number: int, max_lines: int) -> None:
    import pymupdf

    from cyberguard_rag.ingestion.chunkers.semantic_adjusted_v2 import (
        clean_page_text,
        find_repeated_lines,
    )
    from cyberguard_rag.ingestion.toc import extract_toc

    matches = sorted(CORPUS_DIR.rglob(f"{doc_name}*.pdf"))
    if not matches:
        sys.exit(f"No PDF matching '{doc_name}' in {CORPUS_DIR}")
    pdf = matches[0]
    with pymupdf.open(pdf) as doc:
        pages = [page.get_text("text") for page in doc]

    raw = pages[page_number - 1]
    repeated = find_repeated_lines(pages)
    without_toc, toc = extract_toc(pages)
    cleaned = clean_page_text(without_toc[page_number - 1], repeated)

    def show(text: str) -> None:
        lines = [line for line in text.splitlines() if line.strip()]
        for line in lines[:max_lines]:
            print("  " + line)
        if len(lines) > max_lines:
            print(f"  ... ({len(lines) - max_lines} more lines)")

    title(f"BEFORE: raw text extracted by PyMuPDF - {pdf.name}, page {page_number}")
    show(raw)
    title("AFTER: cleaned text (table of contents, headers/footers and page numbers removed)")
    show(cleaned)
    if toc.entries:
        print(f"\n  ({len(toc.entries)} table-of-contents entries moved to a separate table chunk)")


def show_chunks(count: int) -> None:
    path = CHUNKS_DIR / STRATEGY_FILES[CHUNKING_STRATEGY]
    with path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    text_chunks = [c for c in chunks if c.get("chunk_type") == "text"]
    title(f"{count} real chunks from {path.name} ({len(chunks)} chunks in total)")
    step = max(1, len(text_chunks) // (count + 1))
    for chunk in text_chunks[step::step][:count]:
        metadata = {key: value for key, value in chunk.items() if key != "text"}
        print("\nMetadata:")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        print(f"Text ({len(chunk['text'])} characters):")
        print("  " + chunk["text"].replace("\n", "\n  "))
        print("-" * 70)


def show_index() -> None:
    from cyberguard_rag.indexing.store import open_client

    client = open_client(CHROMA_DIR)
    title(f"Vector index (ChromaDB) - {CHROMA_DIR}")
    for collection in client.list_collections():
        sample = collection.get(limit=1, include=["embeddings"])
        dimension = len(sample["embeddings"][0]) if len(sample["embeddings"]) else 0
        space = collection.configuration_json.get("hnsw", {}).get("space")
        marker = "  <- used by the app" if collection.name == CHUNKING_STRATEGY else ""
        print(
            f"  {collection.name:22s} {collection.count():4d} vectors, dimension {dimension}, "
            f"HNSW {space}{marker}"
        )
    print(f"\n  Embedding model: {EMBEDDING_MODEL}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["documents", "text", "chunks", "index"])
    parser.add_argument("--doc", default="access-control-policy", help="PDF name (for 'text')")
    parser.add_argument("--page", type=int, default=1, help="page number (for 'text')")
    parser.add_argument("--lines", type=int, default=25, help="lines shown (for 'text')")
    parser.add_argument("--count", type=int, default=2, help="chunks shown (for 'chunks')")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.step == "documents":
        show_documents()
    elif args.step == "text":
        show_text(args.doc, args.page, args.lines)
    elif args.step == "chunks":
        show_chunks(args.count)
    else:
        show_index()


if __name__ == "__main__":
    main()
