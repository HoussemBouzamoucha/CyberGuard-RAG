import hashlib
import json
from pathlib import Path

from cyberguard_rag.ingestion.toc import document_title, extract_toc, render_toc_chunks
from cyberguard_rag.paths import CHUNKS_DIR, CORPUS_DIR
import pymupdf


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    chunks = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def ingest_pdfs(
    input_dir: Path,
    output_jsonl: Path,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> int:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total_chunks = 0

    pdf_files = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"
    )

    with output_jsonl.open("w", encoding="utf-8") as out:
        for pdf_path in pdf_files:
            rel_path = pdf_path.relative_to(input_dir)
            domain = rel_path.parts[0] if len(rel_path.parts) > 1 else "uncategorized"
            subpath = "/".join(rel_path.parts[1:-1]) or None
            doc_id = file_sha256(pdf_path)[:16]

            with pymupdf.open(pdf_path) as doc:
                page_texts, toc = extract_toc([page.get_text("text") for page in doc])

                for toc_idx, text in enumerate(
                    render_toc_chunks(toc, document_title(pdf_path), chunk_size)
                ):
                    record = {
                        "id": f"{doc_id}_fixed_size_toc_c{toc_idx}",
                        "doc_id": doc_id,
                        "domain": domain,
                        "subpath": subpath,
                        "source": rel_path.as_posix(),
                        "page": toc.first_pdf_page,
                        "chunk_index": toc_idx,
                        "chunk_type": "toc",
                        "chunking_strategy": "fixed_size",
                        "text": text,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_chunks += 1

                for page_idx, raw_text in enumerate(page_texts, start=1):
                    for chunk_idx, text in enumerate(
                        chunk_text(raw_text, chunk_size, overlap)
                    ):
                        record = {
                            "id": f"{doc_id}_fixed_size_p{page_idx}_c{chunk_idx}",
                            "doc_id": doc_id,
                            "domain": domain,
                            "subpath": subpath,
                            "source": rel_path.as_posix(),
                            "page": page_idx,
                            "chunk_index": chunk_idx,
                            "chunk_type": "text",
                            "chunking_strategy": "fixed_size",
                            "text": text,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        total_chunks += 1

    return total_chunks


if __name__ == "__main__":
    count = ingest_pdfs(CORPUS_DIR, CHUNKS_DIR / "chunks.jsonl")
    print(f"Wrote {count} chunks.")
