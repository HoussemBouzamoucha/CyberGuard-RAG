
import hashlib
import json
import re
from pathlib import Path

from cyberguard_rag.ingestion.toc import document_title, extract_toc, render_toc_chunks
from cyberguard_rag.paths import CHUNKS_DIR, CORPUS_DIR

import numpy as np
import pymupdf
import spacy
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = CORPUS_DIR
OUTPUT_FILE = CHUNKS_DIR / "chunk_semantic.jsonl"

MODEL_NAME = "all-MiniLM-L6-v2"

MAX_CHUNK_SIZE = 1500
MIN_CHUNK_SIZE = 400
OVERLAP_SIZE = 200

BREAKPOINT_PERCENTILE = 85

# Load NLP and embedding models once.
nlp = spacy.load("en_core_web_sm")
embedding_model = SentenceTransformer(MODEL_NAME)


# ============================================================
# FILE UTILITIES
# ============================================================

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)

    return h.hexdigest()


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def clean_text(text: str) -> str:
    """
    Normalize extracted PDF text while preserving
    paragraph boundaries.
    """

    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n")

    # Normalize excessive whitespace inside lines.
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    # Remove excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))

    return text.strip()


# ============================================================
# SENTENCE SEGMENTATION
# ============================================================

def split_sentences(text: str) -> list[str]:
    """
    Split extracted text into sentences using spaCy.

    Paragraphs are processed independently to avoid
    accidentally joining separate PDF sections.
    """

    sentences = []

    paragraphs = [
        p.strip()
        for p in text.split("\n\n")
        if p.strip()
    ]

    for paragraph in paragraphs:

        doc = nlp(paragraph)

        for sentence in doc.sents:

            value = sentence.text.strip()

            if value:
                sentences.append(value)

    return sentences


# ============================================================
# SEMANTIC BOUNDARY DETECTION
# ============================================================

def find_semantic_breakpoints(
    sentences: list[str],
    percentile: int = BREAKPOINT_PERCENTILE
) -> list[int]:
    """
    Generate sentence embeddings and identify semantic
    transitions using cosine distance.

    Returns the sentence indexes where new chunks
    should potentially begin.
    """

    if len(sentences) < 3:
        return []

    embeddings = embedding_model.encode(
        sentences,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    distances = []

    for i in range(len(embeddings) - 1):

        similarity = np.dot(
            embeddings[i],
            embeddings[i + 1]
        )

        distance = 1.0 - float(similarity)

        distances.append(distance)

    threshold = np.percentile(
        distances,
        percentile
    )

    breakpoints = []

    for i, distance in enumerate(distances):

        if distance > threshold:
            breakpoints.append(i + 1)

    return breakpoints


# ============================================================
# SEMANTIC GROUP CONSTRUCTION
# ============================================================

def build_semantic_groups(
    sentences: list[str],
    breakpoints: list[int]
) -> list[list[str]]:

    groups = []
    current_group = []

    breakpoint_set = set(breakpoints)

    for i, sentence in enumerate(sentences):

        if i in breakpoint_set and current_group:

            groups.append(current_group)
            current_group = []

        current_group.append(sentence)

    if current_group:
        groups.append(current_group)

    return groups


# ============================================================
# CHUNK SIZE ENFORCEMENT
# ============================================================

def construct_chunks(
    groups: list[list[str]],
    max_size: int = MAX_CHUNK_SIZE,
    min_size: int = MIN_CHUNK_SIZE,
    overlap: int = OVERLAP_SIZE
) -> list[str]:

    chunks = []
    current_sentences = []

    def length_of(sentences):
        return len(" ".join(sentences))

    def flush():
        nonlocal current_sentences

        if current_sentences:
            chunks.append(" ".join(current_sentences).strip())
            current_sentences = []

    for group in groups:

        for sentence in group:

            # Start a new chunk if adding this sentence
            # would exceed the maximum size.
            proposed = current_sentences + [sentence]

            if current_sentences and length_of(proposed) > max_size:

                previous = current_sentences.copy()
                flush()

                # Carry complete trailing sentences as overlap.
                overlap_sentences = []
                overlap_length = 0

                for old_sentence in reversed(previous):

                    candidate_length = (
                        overlap_length
                        + len(old_sentence)
                        + (1 if overlap_sentences else 0)
                    )

                    if candidate_length > overlap:
                        break

                    overlap_sentences.insert(0, old_sentence)
                    overlap_length = candidate_length

                current_sentences = overlap_sentences

            # If overlap + this sentence still exceeds max_size,
            # drop the overlap (never emit an overlap-only chunk).
            # A single sentence longer than max_size is kept intact.
            if (
                current_sentences
                and length_of(current_sentences + [sentence]) > max_size
            ):
                current_sentences = []

            current_sentences.append(sentence)

        # Semantic boundary: end the chunk when the group ends,
        # provided the chunk has reached the minimum size.
        # Smaller chunks continue into the next group.
        if length_of(current_sentences) >= min_size:
            flush()

    flush()

    # Merge undersized chunks with their neighbors when possible.
    merged = []

    for chunk in chunks:

        if (
            merged
            and len(chunk) < min_size
            and len(merged[-1]) + len(chunk) + 1 <= max_size
        ):
            merged[-1] += " " + chunk

        else:
            merged.append(chunk)

    return merged


# ============================================================
# PDF INGESTION
# ============================================================

def ingest_pdfs(
    input_dir: Path,
    output_jsonl: Path
) -> int:

    output_jsonl.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_chunks = 0

    pdf_files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
    )

    with output_jsonl.open("w", encoding="utf-8") as out:

        for pdf_path in pdf_files:

            print(f"Processing: {pdf_path}")

            relative_path = pdf_path.relative_to(input_dir)

            domain = (
                relative_path.parts[0]
                if len(relative_path.parts) > 1
                else "uncategorized"
            )

            subpath = (
                "/".join(relative_path.parts[1:-1]) or None
            )

            doc_id = file_sha256(pdf_path)[:16]

            with pymupdf.open(pdf_path) as pdf:

                page_texts, toc = extract_toc(
                    [page.get_text("text") for page in pdf]
                )

                for toc_idx, toc_text in enumerate(
                    render_toc_chunks(
                        toc,
                        document_title(pdf_path),
                        MAX_CHUNK_SIZE
                    )
                ):
                    record = {
                        "id": f"{doc_id}_semantic_toc_c{toc_idx}",
                        "doc_id": doc_id,
                        "domain": domain,
                        "subpath": subpath,
                        "source": relative_path.as_posix(),
                        "page": toc.first_pdf_page,
                        "chunk_index": toc_idx,
                        "chunk_type": "toc",
                        "chunking_strategy": "semantic",
                        "chunk_size_chars": MAX_CHUNK_SIZE,
                        "overlap_chars_target": OVERLAP_SIZE,
                        "breakpoint_percentile": BREAKPOINT_PERCENTILE,
                        "text": toc_text
                    }
                    out.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    total_chunks += 1

                for page_idx, raw_text in enumerate(page_texts, start=1):

                    cleaned_text = clean_text(raw_text)

                    sentences = split_sentences(cleaned_text)

                    if not sentences:
                        continue

                    # Stage 1: sentence embeddings and
                    # semantic boundary detection.
                    breakpoints = find_semantic_breakpoints(
                        sentences
                    )

                    # Stage 2: group sentences by meaning.
                    groups = build_semantic_groups(
                        sentences,
                        breakpoints
                    )

                    # Stage 3: construct final chunks.
                    chunks = construct_chunks(groups)

                    for chunk_idx, chunk_text in enumerate(chunks):

                        record = {
                            "id": (
                                f"{doc_id}_semantic_"
                                f"p{page_idx}_c{chunk_idx}"
                            ),
                            "doc_id": doc_id,
                            "domain": domain,
                            "subpath": subpath,
                            "source": relative_path.as_posix(),
                            "page": page_idx,
                            "chunk_index": chunk_idx,
                            "chunk_type": "text",
                            "chunking_strategy": "semantic",
                            "chunk_size_chars": MAX_CHUNK_SIZE,
                            "overlap_chars_target": OVERLAP_SIZE,
                            "breakpoint_percentile": (
                                BREAKPOINT_PERCENTILE
                            ),
                            "text": chunk_text
                        }

                        out.write(
                            json.dumps(
                                record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        total_chunks += 1

    return total_chunks


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    count = ingest_pdfs(
        INPUT_DIR,
        OUTPUT_FILE
    )

    print("\nSemantic chunking completed.")
    print(f"Total chunks: {count}")
    print(f"Output: {OUTPUT_FILE}")
