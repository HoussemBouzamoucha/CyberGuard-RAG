import hashlib
import json
import re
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


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Keep blank lines as paragraph separators, but remove repeated blank lines.
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """
    Split an unusually long paragraph at sentence boundaries where possible.
    Fall back to word boundaries if a single sentence is too long.
    """
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])", paragraph)
    pieces: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""

            words = sentence.split()
            word_part = ""
            for word in words:
                candidate = f"{word_part} {word}".strip()
                if len(candidate) > max_chars and word_part:
                    pieces.append(word_part)
                    word_part = word
                else:
                    word_part = candidate
            if word_part:
                pieces.append(word_part)
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sentence

    if current:
        pieces.append(current)

    return pieces


def make_chunks(
    page_text: str,
    chunk_size: int = 1500,
    overlap: int = 250,
) -> list[str]:
    """
    Structure-aware chunking:
    1. Preserve paragraph boundaries.
    2. Pack adjacent paragraphs up to chunk_size.
    3. Split oversized paragraphs at sentence/word boundaries.
    4. Add overlap using whole trailing paragraphs/sentences where possible.

    Sizes are character-based, not token-based.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    text = clean_text(page_text)
    if not text:
        return []

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    units: list[str] = []
    for paragraph in paragraphs:
        units.extend(split_long_paragraph(paragraph, chunk_size))

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for unit in units:
        separator_len = 2 if current else 0
        proposed_len = current_len + separator_len + len(unit)

        if current and proposed_len > chunk_size:
            chunks.append("\n\n".join(current))

            # Carry over complete trailing units to create overlap.
            overlap_units: list[str] = []
            overlap_len = 0
            for previous in reversed(current):
                extra = len(previous) + (2 if overlap_units else 0)
                if overlap_len + extra > overlap:
                    break
                overlap_units.insert(0, previous)
                overlap_len += extra

            current = overlap_units
            current_len = len("\n\n".join(current)) if current else 0

        separator_len = 2 if current else 0
        # A unit is already <= chunk_size, so it always fits in an empty chunk.
        current.append(unit)
        current_len += separator_len + len(unit)

    if current:
        final_chunk = "\n\n".join(current)
        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    # Remove accidental duplicate chunks while preserving order.
    deduplicated: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        normalized = re.sub(r"\s+", " ", chunk).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduplicated.append(chunk)

    return deduplicated


def ingest_pdfs(
    input_dir: Path,
    output_jsonl: Path,
    chunk_size: int = 1500,
    overlap: int = 250,
) -> int:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    total_chunks = 0

    pdf_files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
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
                        "id": f"{doc_id}_structure_aware_toc_c{toc_idx}",
                        "doc_id": doc_id,
                        "domain": domain,
                        "subpath": subpath,
                        "source": rel_path.as_posix(),
                        "page": toc.first_pdf_page,
                        "chunk_index": toc_idx,
                        "chunk_type": "toc",
                        "chunking_strategy": "structure_aware",
                        "chunk_size_chars": chunk_size,
                        "overlap_chars_target": overlap,
                        "text": text,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_chunks += 1

                for page_idx, raw_text in enumerate(page_texts, start=1):
                    page_chunks = make_chunks(
                        raw_text,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )

                    for chunk_idx, chunk in enumerate(page_chunks):
                        record = {
                            "id": f"{doc_id}_structure_aware_p{page_idx}_c{chunk_idx}",
                            "doc_id": doc_id,
                            "domain": domain,
                            "subpath": subpath,
                            "source": rel_path.as_posix(),
                            "page": page_idx,
                            "chunk_index": chunk_idx,
                            "chunk_type": "text",
                            "chunking_strategy": "structure_aware",
                            "chunk_size_chars": chunk_size,
                            "overlap_chars_target": overlap,
                            "text": chunk,
                        }
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        total_chunks += 1

    return total_chunks


if __name__ == "__main__":
    # Separate output file so the original chunks.jsonl remains untouched.
    count = ingest_pdfs(
        input_dir=CORPUS_DIR,
        output_jsonl=CHUNKS_DIR / "chunks_structure_aware.jsonl",
        chunk_size=1500,
        overlap=250,
    )
    print(f"Wrote {count} structure-aware chunks.")
