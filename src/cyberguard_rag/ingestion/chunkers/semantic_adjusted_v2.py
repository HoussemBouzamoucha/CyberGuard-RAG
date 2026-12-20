"""
CyberGuard RAG - adjusted semantic PDF chunker

Output:
    data/processed/chunks/chunk_semantic_adjusted_2.jsonl

Install:
    python -m pip install pymupdf sentence-transformers spacy numpy

This version:
- removes common PDF headers/footers and page-number noise
- turns the table of contents into a Markdown table chunk (see toc.py)
  instead of leaving dot-leader lines in the page text
- keeps headings and list items attached to their content
- detects semantic boundaries using adjacent sentence embeddings
- merges undersized chunks where possible
- adds sentence-level overlap without exceeding the hard size limit
- preserves source document and PDF page metadata
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from cyberguard_rag.ingestion.toc import document_title, extract_toc, render_toc_chunks
from cyberguard_rag.paths import CHUNKS_DIR, CORPUS_DIR
from typing import Any

import numpy as np
import pymupdf
import spacy
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = CORPUS_DIR
OUTPUT_FILE = CHUNKS_DIR / "chunk_semantic_adjusted_2.jsonl"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

MIN_CHUNK_SIZE = 500
TARGET_CHUNK_SIZE = 1000
MAX_CHUNK_SIZE = 1500
OVERLAP_SIZE = 180

BREAKPOINT_PERCENTILE = 85
EMBEDDING_BATCH_SIZE = 64

# Remove short isolated extraction fragments, but retain bullets/headings.
MIN_STANDALONE_LINE_LENGTH = 18

# A line appearing on this fraction of a document's pages is treated
# as a likely repeated header/footer (provided it is short).
REPEATED_LINE_PAGE_RATIO = 0.35


# ============================================================
# MODELS
# ============================================================

print("Loading multilingual sentence segmenter...")
nlp = spacy.blank("xx")
nlp.add_pipe("sentencizer")

print(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
print("Models loaded.")


# ============================================================
# DOCUMENT UTILITIES
# ============================================================

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_line(line: str) -> str:
    line = line.replace("\u00a0", " ")
    line = re.sub(r"[ \t]+", " ", line)
    return line.strip()


def is_page_number_line(line: str) -> bool:
    value = line.strip().lower()
    return bool(
        re.fullmatch(
            r"(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?",
            value
        )
    )


def is_bullet(line: str) -> bool:
    return bool(
        re.match(
            r"^\s*(?:[-*•▪◦‣]|\d+[.)]|[a-zA-Z][.)])\s+",
            line
        )
    )


def is_heading(line: str) -> bool:
    value = line.strip()

    if not value or len(value) > 110:
        return False

    # Numbered headings, e.g. 2, 2.1, 2.1.3.
    if re.match(r"^\d+(?:\.\d+)*[.)]?\s+\S", value):
        return True

    letters = [char for char in value if char.isalpha()]
    if letters:
        uppercase_ratio = (
            sum(char.isupper() for char in letters) / len(letters)
        )
        if uppercase_ratio >= 0.78 and len(value) <= 90:
            return True

    # Short title-like line without sentence-ending punctuation.
    if (
        len(value.split()) <= 9
        and not re.search(r"[.!?;:,]$", value)
        and len(value) <= 75
    ):
        return True

    return False


# ============================================================
# PDF CLEANING
# ============================================================

def find_repeated_lines(page_texts: list[str]) -> set[str]:
    """
    Find short lines repeated across multiple pages. These are often
    document titles, confidentiality labels, running headers or footers.
    """
    page_count = len(page_texts)
    if page_count < 3:
        return set()

    counts = Counter()

    for text in page_texts:
        page_lines = {
            normalize_line(line).lower()
            for line in text.splitlines()
            if normalize_line(line)
        }
        counts.update(page_lines)

    minimum_pages = max(
        3,
        int(np.ceil(page_count * REPEATED_LINE_PAGE_RATIO))
    )

    repeated = set()

    for line, count in counts.items():
        if count >= minimum_pages and len(line) <= 100:
            repeated.add(line)

    return repeated


def clean_page_text(
    page_text: str,
    repeated_lines: set[str]
) -> str:
    cleaned = []

    for raw_line in page_text.splitlines():
        line = normalize_line(raw_line)

        if not line:
            cleaned.append("")
            continue

        if is_page_number_line(line):
            continue

        if line.lower() in repeated_lines:
            continue

        # Remove isolated extraction debris, but keep bullets and
        # short headings because they may carry useful structure.
        if (
            len(line) < MIN_STANDALONE_LINE_LENGTH
            and len(line.split()) <= 2
            and not is_bullet(line)
            and not is_heading(line)
            and not re.search(r"[.!?]$", line)
        ):
            continue

        cleaned.append(line)

    text = "\n".join(cleaned)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ============================================================
# TEXT TO STRUCTURAL UNITS
# ============================================================

def split_oversized_text(text: str, max_chars: int) -> list[str]:
    """Split an oversized sentence/list item at word boundaries."""
    text = text.strip()

    if len(text) <= max_chars:
        return [text]

    words = text.split()
    parts = []
    current = ""

    for word in words:
        candidate = word if not current else current + " " + word

        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            parts.append(current)
            current = ""

        if len(word) > max_chars:
            for start in range(0, len(word), max_chars):
                parts.append(word[start:start + max_chars])
        else:
            current = word

    if current:
        parts.append(current)

    return parts


def paragraph_to_units(paragraph: str) -> list[str]:
    """
    Convert a paragraph into sentence units. A paragraph that is a
    bullet/list item is kept as one unit when possible.
    """
    paragraph = paragraph.strip()
    if not paragraph:
        return []

    lines = [
        normalize_line(line)
        for line in paragraph.splitlines()
        if normalize_line(line)
    ]

    # Preserve a list item as a unit.
    if len(lines) == 1 and is_bullet(lines[0]):
        return split_oversized_text(lines[0], MAX_CHUNK_SIZE)

    # If this is a short heading, return it as a heading unit.
    if len(lines) == 1 and is_heading(lines[0]):
        return [lines[0]]

    text = " ".join(lines)
    doc = nlp(text)

    units = []
    for sentence in doc.sents:
        value = sentence.text.strip()
        if value:
            units.extend(
                split_oversized_text(value, MAX_CHUNK_SIZE)
            )

    return units


def extract_units(page_text: str) -> list[str]:
    """
    Preserve paragraph boundaries and attach a pending heading to
    the first sentence/list item that follows it.
    """
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", page_text)
        if paragraph.strip()
    ]

    units = []
    pending_heading = None

    for paragraph in paragraphs:
        lines = [
            normalize_line(line)
            for line in paragraph.splitlines()
            if normalize_line(line)
        ]

        if len(lines) == 1 and is_heading(lines[0]):
            pending_heading = lines[0]
            continue

        paragraph_units = paragraph_to_units(paragraph)

        if not paragraph_units:
            continue

        if pending_heading:
            paragraph_units[0] = (
                pending_heading + "\n" + paragraph_units[0]
            )
            pending_heading = None

        units.extend(paragraph_units)

    if pending_heading:
        units.append(pending_heading)

    # Final guard: no unit can exceed the maximum.
    safe_units = []
    for unit in units:
        safe_units.extend(
            split_oversized_text(unit, MAX_CHUNK_SIZE)
        )

    return safe_units


# ============================================================
# SEMANTIC DISTANCES
# ============================================================

def semantic_distances(units: list[str]) -> np.ndarray:
    if len(units) < 2:
        return np.array([], dtype=np.float32)

    vectors = embedding_model.encode(
        units,
        batch_size=EMBEDDING_BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    similarities = np.sum(
        vectors[:-1] * vectors[1:],
        axis=1
    )

    return 1.0 - similarities


# ============================================================
# INITIAL SEMANTIC GROUPING
# ============================================================

def build_semantic_groups(units: list[str]) -> list[list[str]]:
    """
    Split at high semantic-distance boundaries, while also respecting
    target and maximum chunk sizes.
    """
    if not units:
        return []

    distances = semantic_distances(units)

    if len(distances) >= 4:
        threshold = float(
            np.percentile(distances, BREAKPOINT_PERCENTILE)
        )
    else:
        # Too few boundaries for a stable percentile.
        threshold = float("inf")

    groups = []
    current = []
    current_chars = 0

    for index, unit in enumerate(units):
        unit_len = len(unit)
        added_len = unit_len + (1 if current else 0)

        if current and current_chars + added_len > MAX_CHUNK_SIZE:
            groups.append(current)
            current = []
            current_chars = 0
            added_len = unit_len

        semantic_break = (
            index > 0
            and index - 1 < len(distances)
            and distances[index - 1] >= threshold
        )

        minimum_reached = current_chars >= MIN_CHUNK_SIZE

        # Split at a semantic boundary once the minimum size is
        # reached, or when the target size would be exceeded.
        # (Requiring target_reached here made semantic breaks dead
        # code: the size check always fired first.)
        if current and (
            current_chars + added_len > TARGET_CHUNK_SIZE
            or (semantic_break and minimum_reached)
        ):
            groups.append(current)
            current = []
            current_chars = 0
            added_len = unit_len

        current.append(unit)
        current_chars += added_len

    if current:
        groups.append(current)

    return groups


# ============================================================
# MERGE UNDERSIZED GROUPS
# ============================================================

def group_length(group: list[str]) -> int:
    return len(" ".join(group))


def merge_small_groups(groups: list[list[str]]) -> list[list[str]]:
    """
    Merge groups shorter than MIN_CHUNK_SIZE with a neighboring group
    whenever the result stays within MAX_CHUNK_SIZE.

    This reduces tiny fragments without blindly merging unrelated
    content across the hard limit.
    """
    groups = [list(group) for group in groups if group]

    index = 0
    while index < len(groups):
        if group_length(groups[index]) >= MIN_CHUNK_SIZE:
            index += 1
            continue

        current_len = group_length(groups[index])

        # Prefer merging with the next group.
        if index + 1 < len(groups):
            next_len = group_length(groups[index + 1])
            combined_len = current_len + 1 + next_len

            if combined_len <= MAX_CHUNK_SIZE:
                groups[index].extend(groups[index + 1])
                del groups[index + 1]
                continue

        # Otherwise try merging with the previous group.
        if index > 0:
            previous_len = group_length(groups[index - 1])
            combined_len = previous_len + 1 + current_len

            if combined_len <= MAX_CHUNK_SIZE:
                groups[index - 1].extend(groups[index])
                del groups[index]
                index = max(0, index - 1)
                continue

        # Cannot merge without exceeding the maximum.
        index += 1

    return groups


# ============================================================
# OVERLAP AND FINAL CHUNKS
# ============================================================

def add_overlap_to_groups(
    groups: list[list[str]]
) -> list[str]:
    """
    Add complete trailing units from the previous group. The current
    group's own content is never removed. If overlap would exceed the
    maximum, the oldest overlap units are removed.
    """
    final_chunks = []

    for index, group in enumerate(groups):
        own_text = " ".join(group)

        if index == 0:
            final_chunks.append(own_text)
            continue

        previous_group = groups[index - 1]
        overlap_units = []
        overlap_chars = 0

        for unit in reversed(previous_group):
            candidate_len = (
                len(unit)
                if not overlap_units
                else overlap_chars + 1 + len(unit)
            )

            if candidate_len > OVERLAP_SIZE:
                break

            overlap_units.insert(0, unit)
            overlap_chars = candidate_len

        # Remove overlap units until the hard maximum is respected.
        while overlap_units:
            overlap_text = " ".join(overlap_units)
            combined = overlap_text + " " + own_text

            if len(combined) <= MAX_CHUNK_SIZE:
                break

            overlap_units.pop(0)

        if overlap_units:
            final_chunks.append(
                " ".join(overlap_units) + " " + own_text
            )
        else:
            final_chunks.append(own_text)

    for chunk in final_chunks:
        if len(chunk) > MAX_CHUNK_SIZE:
            raise ValueError(
                f"Hard chunk-size limit violated: {len(chunk)}"
            )

    return final_chunks


def chunk_page(page_text: str) -> list[str]:
    units = extract_units(page_text)

    if not units:
        return []

    groups = build_semantic_groups(units)
    groups = merge_small_groups(groups)

    return add_overlap_to_groups(groups)


# ============================================================
# PDF INGESTION
# ============================================================

def ingest_pdfs(
    input_dir: Path,
    output_file: Path
) -> int:
    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir.resolve()}"
        )

    pdf_files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found under: {input_dir.resolve()}"
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    total_chunks = 0
    toc_chunks = 0
    skipped_empty_pages = 0

    with output_file.open("w", encoding="utf-8") as out:
        for pdf_path in pdf_files:
            relative_path = pdf_path.relative_to(input_dir)
            doc_id = file_sha256(pdf_path)[:16]

            domain = (
                relative_path.parts[0]
                if len(relative_path.parts) > 1
                else "uncategorized"
            )

            subpath = (
                "/".join(relative_path.parts[1:-1]) or None
            )

            print(f"\nProcessing: {relative_path}")

            with pymupdf.open(pdf_path) as pdf:
                page_texts = [
                    page.get_text("text")
                    for page in pdf
                ]

                # Detect running headers/footers before TOC removal can
                # empty TOC-only pages.
                repeated_lines = find_repeated_lines(page_texts)

                page_texts, toc = extract_toc(page_texts)

                for toc_index, toc_text in enumerate(
                    render_toc_chunks(
                        toc,
                        document_title(pdf_path),
                        MAX_CHUNK_SIZE
                    )
                ):
                    record = {
                        "id": f"{doc_id}_semantic_adjusted_v2_toc_c{toc_index}",
                        "doc_id": doc_id,
                        "domain": domain,
                        "subpath": subpath,
                        "source": relative_path.as_posix(),
                        "page": toc.first_pdf_page,
                        "chunk_index": toc_index,
                        "chunk_type": "toc",
                        "chunking_strategy": "semantic_adjusted_v2",
                        "chunk_size_chars": MAX_CHUNK_SIZE,
                        "target_chunk_size_chars": TARGET_CHUNK_SIZE,
                        "min_chunk_size_chars": MIN_CHUNK_SIZE,
                        "overlap_chars_target": OVERLAP_SIZE,
                        "breakpoint_percentile": BREAKPOINT_PERCENTILE,
                        "text": toc_text
                    }
                    out.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )
                    total_chunks += 1
                    toc_chunks += 1

                for page_number, raw_text in enumerate(
                    page_texts,
                    start=1
                ):
                    if not raw_text.strip():
                        skipped_empty_pages += 1
                        continue

                    cleaned_text = clean_page_text(
                        raw_text,
                        repeated_lines
                    )

                    chunks = chunk_page(cleaned_text)

                    for chunk_index, chunk_text in enumerate(chunks):
                        if not chunk_text.strip():
                            continue

                        if len(chunk_text) > MAX_CHUNK_SIZE:
                            raise ValueError(
                                f"Oversized chunk: {relative_path}, "
                                f"page {page_number}, "
                                f"{len(chunk_text)} characters"
                            )

                        record: dict[str, Any] = {
                            "id": (
                                f"{doc_id}_semantic_adjusted_v2_"
                                f"p{page_number}_c{chunk_index}"
                            ),
                            "doc_id": doc_id,
                            "domain": domain,
                            "subpath": subpath,
                            "source": relative_path.as_posix(),
                            "page": page_number,
                            "chunk_index": chunk_index,
                            "chunk_type": "text",
                            "chunking_strategy": "semantic_adjusted_v2",
                            "chunk_size_chars": MAX_CHUNK_SIZE,
                            "target_chunk_size_chars": TARGET_CHUNK_SIZE,
                            "min_chunk_size_chars": MIN_CHUNK_SIZE,
                            "overlap_chars_target": OVERLAP_SIZE,
                            "breakpoint_percentile": BREAKPOINT_PERCENTILE,
                            "text": chunk_text
                        }

                        out.write(
                            json.dumps(
                                record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                        total_chunks += 1

                    print(
                        f"  Page {page_number}: "
                        f"{len(chunks)} chunks"
                    )

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"PDF files processed: {len(pdf_files)}")
    print(f"Chunks generated: {total_chunks}")
    print(f"TOC table chunks: {toc_chunks}")
    print(f"Empty pages skipped: {skipped_empty_pages}")
    print(f"Output: {output_file.resolve()}")
    print("=" * 60)

    return total_chunks


if __name__ == "__main__":
    ingest_pdfs(INPUT_DIR, OUTPUT_FILE)
