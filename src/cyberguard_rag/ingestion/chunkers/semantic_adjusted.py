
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
OUTPUT_FILE = CHUNKS_DIR / "chunk_semantic_adjusted.jsonl"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

MAX_CHUNK_SIZE = 1500
MIN_CHUNK_SIZE = 400
OVERLAP_SIZE = 200

BREAKPOINT_PERCENTILE = 85

# Sentence-transformer embedding batch size
EMBEDDING_BATCH_SIZE = 64


# ============================================================
# INITIALIZE MODELS
# ============================================================

print("Loading sentence segmentation pipeline...")

nlp = spacy.blank("xx")
nlp.add_pipe("sentencizer")

print("Loading embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("Models loaded successfully.")


# ============================================================
# FILE HASH
# ============================================================

def file_sha256(path: Path) -> str:
    """
    Generate a stable document identifier using SHA-256.
    """

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)

    return h.hexdigest()


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text: str) -> str:
    """
    Normalize PDF-extracted text without removing paragraph
    or line boundaries.
    """

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove excessive horizontal whitespace.
    text = re.sub(r"[ \t]+", " ", text)

    # Normalize excessive blank lines.
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# HEADING DETECTION
# ============================================================

def is_heading(line: str) -> bool:
    """
    Heuristic heading detection.

    Identifies common heading formats:
    - Numbered headings
    - Short uppercase headings
    - Short lines without sentence-ending punctuation
    """

    line = line.strip()

    if not line:
        return False

    if len(line) > 100:
        return False

    # Numbered headings: 1. Introduction, 2.1 Scope, etc.
    if re.match(r"^\d+(\.\d+)*[\s.)-]+[A-Z]", line):
        return True

    # Uppercase headings.
    letters = [c for c in line if c.isalpha()]

    if letters:
        uppercase_ratio = sum(c.isupper() for c in letters) / len(letters)

        if uppercase_ratio > 0.75 and len(line) <= 80:
            return True

    # Short title-like lines without sentence-ending punctuation.
    if (
        len(line.split()) <= 10
        and not re.search(r"[.!?;:]$", line)
    ):
        return True

    return False


# ============================================================
# STRUCTURAL TEXT EXTRACTION
# ============================================================

def extract_text_units(page_text: str) -> list[str]:
    """
    Convert page text into meaningful units.

    Each unit is usually:
    - A sentence
    - A heading
    - A bullet/list item

    Headings are attached to the first sentence of the
    following paragraph where possible.
    """

    text = normalize_text(page_text)

    if not text:
        return []

    lines = text.split("\n")

    paragraphs = []
    current_paragraph = []

    for line in lines:

        line = line.strip()

        if not line:
            if current_paragraph:
                paragraphs.append("\n".join(current_paragraph))
                current_paragraph = []

            continue

        current_paragraph.append(line)

    if current_paragraph:
        paragraphs.append("\n".join(current_paragraph))

    units = []
    pending_heading = None

    for paragraph in paragraphs:

        paragraph = paragraph.strip()

        if not paragraph:
            continue

        lines = paragraph.split("\n")

        # Handle a paragraph containing a heading.
        if len(lines) == 1 and is_heading(paragraph):

            pending_heading = paragraph
            continue

        # Multi-line paragraph: PDF lines are layout wraps, not
        # sentence boundaries. Re-join wrapped lines into a buffer
        # and only break the buffer at bullets or real headings.
        if len(lines) > 1:

            buffer = []
            buffer_is_bullet = False

            def flush_buffer():
                nonlocal buffer, buffer_is_bullet, pending_heading

                if not buffer:
                    return

                text_value = " ".join(buffer)

                if buffer_is_bullet:
                    pieces = [text_value]
                else:
                    pieces = [
                        s.text.strip()
                        for s in nlp(text_value).sents
                        if s.text.strip()
                    ]

                for piece in pieces:
                    if pending_heading:
                        piece = pending_heading + "\n" + piece
                        pending_heading = None

                    units.append(piece)

                buffer = []
                buffer_is_bullet = False

            for line in lines:

                line = line.strip()

                if not line:
                    continue

                is_bullet = bool(
                    re.match(
                        r"^([-*•▪◦]|\d+[.)])\s+",
                        line
                    )
                )

                # A heading can only start after a completed
                # sentence; otherwise a short wrapped line
                # would be mistaken for a heading.
                at_boundary = (
                    not buffer
                    or bool(re.search(r"[.!?:;]$", buffer[-1]))
                )

                if is_bullet:

                    flush_buffer()
                    buffer = [line]
                    buffer_is_bullet = True

                elif at_boundary and is_heading(line):

                    flush_buffer()
                    pending_heading = line

                else:

                    buffer.append(line)

            flush_buffer()

            continue

        # Process a normal paragraph using spaCy.
        doc = nlp(paragraph)

        for sentence in doc.sents:

            sentence_text = sentence.text.strip()

            if not sentence_text:
                continue

            if pending_heading:
                sentence_text = (
                    pending_heading
                    + "\n"
                    + sentence_text
                )

                pending_heading = None

            units.append(sentence_text)

    # Preserve a final heading if no following text exists.
    if pending_heading:
        units.append(pending_heading)

    return units


# ============================================================
# SPLIT OVERSIZED UNITS
# ============================================================

def split_long_unit(text: str, max_size: int) -> list[str]:
    """
    Ensure that a single sentence or list item cannot exceed
    the maximum chunk size.

    First tries word boundaries.
    Falls back to character splitting for extremely long words.
    """

    text = text.strip()

    if len(text) <= max_size:
        return [text]

    words = text.split()

    parts = []
    current = ""

    for word in words:

        candidate = word if not current else current + " " + word

        if len(candidate) <= max_size:

            current = candidate

        else:

            if current:
                parts.append(current)

            # Handle a single oversized word.
            if len(word) > max_size:

                for i in range(0, len(word), max_size):
                    parts.append(word[i:i + max_size])

                current = ""

            else:

                current = word

    if current:
        parts.append(current)

    return parts


# ============================================================
# PREPARE SEMANTIC UNITS
# ============================================================

def prepare_units(page_text: str) -> list[str]:
    """
    Extract structural units and enforce maximum unit size.
    """

    raw_units = extract_text_units(page_text)

    units = []

    for unit in raw_units:

        parts = split_long_unit(unit, MAX_CHUNK_SIZE)

        for part in parts:

            part = part.strip()

            if part:
                units.append(part)

    return units


# ============================================================
# SEMANTIC BOUNDARY DETECTION
# ============================================================

def calculate_semantic_distances(
    units: list[str]
) -> np.ndarray:
    """
    Calculate cosine distance between consecutive units.

    A high distance means that two consecutive units are
    semantically less similar.
    """

    if len(units) < 2:
        return np.array([])

    embeddings = embedding_model.encode(
        units,
        batch_size=EMBEDDING_BATCH_SIZE,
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

        distance = 1.0 - similarity

        distances.append(float(distance))

    return np.array(distances)


# ============================================================
# SEMANTIC CHUNK CONSTRUCTION
# ============================================================

def semantic_chunk(
    units: list[str]
) -> list[str]:
    """
    Construct chunks using semantic boundaries and size limits.

    A boundary is preferred when:
    - Semantic distance exceeds the percentile threshold.
    - The current chunk has reached the minimum size.

    The maximum size is always enforced.
    """

    if not units:
        return []

    if len(units) == 1:

        return split_long_unit(
            units[0],
            MAX_CHUNK_SIZE
        )

    distances = calculate_semantic_distances(units)

    if len(distances) == 0:
        return [" ".join(units)]

    threshold = np.percentile(
        distances,
        BREAKPOINT_PERCENTILE
    )

    chunks = []

    current_units = []
    current_length = 0

    for i, unit in enumerate(units):

        unit_length = len(unit)

        # A safety check: units should already be within limit.
        if unit_length > MAX_CHUNK_SIZE:

            raise ValueError(
                "Unit exceeds MAX_CHUNK_SIZE after preprocessing."
            )

        # Check whether adding the unit would exceed the limit.
        would_exceed_max = (
            current_length + unit_length + 1 > MAX_CHUNK_SIZE
        )

        # Semantic distance between the previous unit and this one.
        # distances[k] is the distance between units k and k + 1,
        # so the boundary before unit i is distances[i - 1].
        semantic_break = (
            i > 0
            and distances[i - 1] >= threshold
        )

        minimum_reached = (
            current_length >= MIN_CHUNK_SIZE
        )

        should_split = (
            current_units
            and (
                would_exceed_max
                or (semantic_break and minimum_reached)
            )
        )

        if should_split:

            chunks.append(" ".join(current_units))

            current_units = []
            current_length = 0

        # Add the current unit.
        current_units.append(unit)

        current_length += (
            unit_length
            if current_length == 0
            else unit_length + 1
        )

    if current_units:

        chunks.append(" ".join(current_units))

    # Final safety check.
    for chunk in chunks:

        if len(chunk) > MAX_CHUNK_SIZE:

            raise ValueError(
                f"Chunk exceeds maximum size: {len(chunk)}"
            )

    return chunks


# ============================================================
# OVERLAP
# ============================================================

def add_overlap(
    chunks: list[str]
) -> list[str]:
    """
    Add trailing context from the previous chunk.

    Overlap is approximated using complete sentences/units.
    The maximum chunk size remains enforced.

    If the previous unit is too large, it is skipped rather
    than creating an oversized chunk.
    """

    if not chunks:
        return []

    result = []

    for i, chunk in enumerate(chunks):

        if i == 0:

            result.append(chunk)
            continue

        previous_units = chunk_units_for_overlap(
            chunks[i - 1]
        )

        overlap_units = []
        overlap_length = 0

        for unit in reversed(previous_units):

            unit_length = len(unit)

            if (
                overlap_length
                + unit_length
                + (1 if overlap_units else 0)
                > OVERLAP_SIZE
            ):
                break

            overlap_units.insert(0, unit)

            overlap_length += (
                unit_length
                if overlap_length == 0
                else unit_length + 1
            )

        overlap_text = " ".join(overlap_units)

        if overlap_text:

            combined = overlap_text + " " + chunk

            if len(combined) <= MAX_CHUNK_SIZE:

                result.append(combined)

            else:

                # Reduce overlap until the hard limit is met.
                while overlap_units:

                    overlap_units.pop(0)

                    overlap_text = " ".join(overlap_units)

                    combined = (
                        overlap_text + " " + chunk
                        if overlap_text
                        else chunk
                    )

                    if len(combined) <= MAX_CHUNK_SIZE:
                        break

                result.append(combined)

        else:

            result.append(chunk)

    return result


def chunk_units_for_overlap(chunk: str) -> list[str]:
    """
    Recover sentence-like units from a previous chunk.

    The overlap is approximate because the semantic chunk
    builder may have joined multiple original units.
    """

    doc = nlp(chunk)

    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]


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

    pdf_files = sorted(
        p
        for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".pdf"
    )

    if not pdf_files:

        raise FileNotFoundError(
            f"No PDF files found in {input_dir.resolve()}"
        )

    total_chunks = 0

    with output_jsonl.open(
        "w",
        encoding="utf-8"
    ) as out:

        for pdf_path in pdf_files:

            print(f"\nProcessing: {pdf_path}")

            rel_path = pdf_path.relative_to(input_dir)

            domain = (
                rel_path.parts[0]
                if len(rel_path.parts) > 1
                else "uncategorized"
            )

            subpath = (
                "/".join(rel_path.parts[1:-1])
                or None
            )

            doc_id = file_sha256(pdf_path)[:16]

            with pymupdf.open(pdf_path) as doc:

                page_texts, toc = extract_toc(
                    [page.get_text("text") for page in doc]
                )

                for toc_idx, toc_text in enumerate(
                    render_toc_chunks(
                        toc,
                        document_title(pdf_path),
                        MAX_CHUNK_SIZE
                    )
                ):
                    record = {
                        "id": f"{doc_id}_semantic_adjusted_toc_c{toc_idx}",
                        "doc_id": doc_id,
                        "domain": domain,
                        "subpath": subpath,
                        "source": rel_path.as_posix(),
                        "page": toc.first_pdf_page,
                        "chunk_index": toc_idx,
                        "chunk_type": "toc",
                        "chunking_strategy": "semantic_adjusted",
                        "chunk_size_chars": MAX_CHUNK_SIZE,
                        "overlap_chars_target": OVERLAP_SIZE,
                        "breakpoint_percentile": BREAKPOINT_PERCENTILE,
                        "text": toc_text
                    }
                    out.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    total_chunks += 1

                for page_idx, raw_text in enumerate(
                    page_texts,
                    start=1
                ):

                    if not raw_text.strip():
                        print(
                            f"  Skipping empty page {page_idx}"
                        )
                        continue

                    units = prepare_units(raw_text)

                    if not units:
                        continue

                    chunks = semantic_chunk(units)

                    chunks = add_overlap(chunks)

                    for chunk_idx, chunk in enumerate(chunks):

                        # Final hard-limit validation.
                        if len(chunk) > MAX_CHUNK_SIZE:

                            raise ValueError(
                                f"Oversized chunk in {pdf_path}, "
                                f"page {page_idx}: {len(chunk)} chars"
                            )

                        record = {

                            "id": (
                                f"{doc_id}_semantic_adjusted_"
                                f"p{page_idx}_c{chunk_idx}"
                            ),

                            "doc_id": doc_id,

                            "domain": domain,

                            "subpath": subpath,

                            "source": rel_path.as_posix(),

                            "page": page_idx,

                            "chunk_index": chunk_idx,

                            "chunk_type": "text",

                            "chunking_strategy": "semantic_adjusted",

                            "chunk_size_chars": MAX_CHUNK_SIZE,

                            "overlap_chars_target": OVERLAP_SIZE,

                            "breakpoint_percentile": (
                                BREAKPOINT_PERCENTILE
                            ),

                            "text": chunk
                        }

                        out.write(
                            json.dumps(
                                record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        total_chunks += 1

                    print(
                        f"  Page {page_idx}: "
                        f"{len(units)} units -> "
                        f"{len(chunks)} chunks"
                    )

    return total_chunks


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CYBERGUARD RAG - SEMANTIC CHUNKING")
    print("=" * 60)

    count = ingest_pdfs(
        INPUT_DIR,
        OUTPUT_FILE
    )

    print("\n" + "=" * 60)

    print(f"Total chunks generated: {count}")

    print(
        f"Output file: {OUTPUT_FILE.resolve()}"
    )

    print("=" * 60)
