"""
Table-of-contents handling shared by every chunker.

PDF tables of contents arrive as dot-leader lines such as

    Purpose.........................................1
    2.1
    IOC Staff Process Flowchart.....................2

Left in the page text they add noise to embeddings and pull TOC fragments
into retrieval results. Instead, each document's TOC is:

1. removed from the page text (only the TOC lines: TOC pages also hold
   real policy text, so whole pages are never dropped unless nothing but
   TOC leftovers remain), and
2. re-emitted as a Markdown table ("Section" | "Page") in one dedicated
   chunk per document, split into parts with a repeated header if it
   exceeds the chunker's size limit.

Page numbers in the table are the numbers printed in the TOC, which can
differ from the PDF page index (e.g. front matter numbered i, ii).
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

# "Title ....... 12" (leaders may contain spaces: "Title.... ..... 12").
_ENTRY_RE = re.compile(r"^(?P<title>.*?[A-Za-z].*?)\s*\.{3,}[.\s]*(?P<page>\d{1,4})\s*$")
# A section number alone on its line, printed before its entry.
_NUMBER_ONLY_RE = re.compile(r"^\d+(?:\.\d+)*\.?$")
# A section number at the start of the title: "4.10 Initiate ...".
_LEADING_NUMBER_RE = re.compile(r"^(?P<number>\d+(?:\.\d+)*)\.?\s+(?P<title>\S.*)$")
_HEADING_RE = re.compile(r"^(?:table\s+of\s+contents|contents)$", re.IGNORECASE)

# A page that held TOC entries is dropped entirely when fewer than this
# many letters remain after removing them (running headers, dates, "ii").
MIN_LETTERS_AFTER_TOC = 150


@dataclass
class TocEntry:
    number: str | None
    title: str
    page: str


@dataclass
class Toc:
    entries: list[TocEntry] = field(default_factory=list)
    pdf_pages: list[int] = field(default_factory=list)  # 1-based

    @property
    def first_pdf_page(self) -> int | None:
        return self.pdf_pages[0] if self.pdf_pages else None


def _strip_page(page_text: str) -> tuple[str, list[TocEntry]]:
    lines = page_text.splitlines()
    entries: list[TocEntry] = []
    drop: set[int] = set()

    for i, raw in enumerate(lines):
        line = " ".join(raw.split())
        match = _ENTRY_RE.match(line)
        if not match:
            continue

        drop.add(i)
        title = match.group("title").strip()
        number = None

        leading = _LEADING_NUMBER_RE.match(title)
        if leading:
            number, title = leading.group("number"), leading.group("title")
        else:
            # Number printed on the previous non-blank line.
            j = i - 1
            while j >= 0 and not lines[j].strip():
                j -= 1
            if j >= 0 and j not in drop and _NUMBER_ONLY_RE.match(lines[j].strip()):
                number = lines[j].strip().rstrip(".")
                drop.add(j)

        # The TOC listing itself ("Table of Contents ..... 1").
        if _HEADING_RE.match(title):
            continue

        entries.append(TocEntry(number=number, title=title, page=match.group("page")))

    if not drop:
        return page_text, []

    for i, raw in enumerate(lines):
        if _HEADING_RE.match(raw.strip()):
            drop.add(i)

    remaining = "\n".join(line for i, line in enumerate(lines) if i not in drop)
    if sum(ch.isalpha() for ch in remaining) < MIN_LETTERS_AFTER_TOC:
        remaining = ""

    return remaining, entries


def extract_toc(page_texts: list[str]) -> tuple[list[str], Toc]:
    """
    Remove TOC lines from every page of one document.

    Returns the cleaned page texts (same length and order as the input,
    so page numbering is unchanged) and the document's parsed TOC.
    """
    toc = Toc()
    cleaned: list[str] = []

    for page_number, text in enumerate(page_texts, start=1):
        remaining, entries = _strip_page(text)
        cleaned.append(remaining)
        if entries:
            toc.entries.extend(entries)
            toc.pdf_pages.append(page_number)

    return cleaned, toc


def document_title(pdf_path: Path) -> str:
    """'access-control-policy.pdf' -> 'Access Control Policy'."""
    words = re.split(r"[-_\s]+", pdf_path.stem)
    return " ".join(word.capitalize() for word in words if word)


def _escape(cell: str) -> str:
    return cell.replace("|", "\\|")


def render_toc_chunks(toc: Toc, title: str, max_chars: int) -> list[str]:
    """
    Render a TOC as Markdown table chunks no longer than max_chars.
    Each part repeats the title line and table header.
    """
    if not toc.entries:
        return []

    numbered = any(entry.number for entry in toc.entries)
    if numbered:
        header = "| No. | Section | Page |\n|---|---|---|"
        rows = [
            f"| {entry.number or ''} | {_escape(entry.title)} | {entry.page} |"
            for entry in toc.entries
        ]
    else:
        header = "| Section | Page |\n|---|---|"
        rows = [f"| {_escape(entry.title)} | {entry.page} |" for entry in toc.entries]

    def heading(part: int, total: int) -> str:
        suffix = f" (part {part}/{total})" if total > 1 else ""
        return f"Table of Contents - {title}{suffix}"

    # Reserve room for the longest possible heading, then pack rows.
    reserve = len(heading(99, 99)) + 1 + len(header)
    if reserve >= max_chars:
        raise ValueError(f"max_chars={max_chars} too small for a TOC table header")

    groups: list[list[str]] = [[]]
    size = reserve
    for row in rows:
        row_len = 1 + len(row)
        if groups[-1] and size + row_len > max_chars:
            groups.append([])
            size = reserve
        groups[-1].append(row)
        size += row_len

    total = len(groups)
    chunks = [
        "\n".join([heading(part, total), header, *group])
        for part, group in enumerate(groups, start=1)
    ]

    for chunk in chunks:
        if len(chunk) > max_chars:
            raise ValueError(
                f"TOC row longer than max_chars={max_chars} in '{title}'"
            )

    return chunks
