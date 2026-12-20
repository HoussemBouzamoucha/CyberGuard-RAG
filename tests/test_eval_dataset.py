"""
Integrity checks for the evaluation set: every evidence quote must still be
found on the PDF page it cites, so the answer key cannot silently drift from
the corpus.
"""

import json

import pymupdf
import pytest

from cyberguard_rag.paths import CORPUS_DIR, EVAL_DATASETS_DIR

DATASET = EVAL_DATASETS_DIR / "retrieval_eval_v1.jsonl"
TYPES = {"single_fact", "list", "multi_page", "multi_doc", "coverage_toc", "unanswerable"}


def _norm(text: str) -> str:
    # PDF extraction turns curly apostrophes into U+FFFD; normalise both sides.
    for ch in ("�", "’", "‘"):
        text = text.replace(ch, "'")
    return " ".join(text.split()).lower()


def _items() -> list[dict]:
    with DATASET.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def corpus_pages() -> dict[str, list[str]]:
    pages = {}
    for pdf in CORPUS_DIR.rglob("*.pdf"):
        with pymupdf.open(pdf) as doc:
            pages[pdf.relative_to(CORPUS_DIR).as_posix()] = [
                _norm(page.get_text("text")) for page in doc
            ]
    return pages


def test_schema():
    items = _items()
    ids = [item["id"] for item in items]
    assert len(ids) == len(set(ids))
    for item in items:
        assert item["type"] in TYPES, item["id"]
        assert item["question"].strip() and item["reference_answer"].strip()
        assert len(item["expected"]) == len(item["evidence"]), item["id"]
        assert item["answerable"] == bool(item["expected"]), item["id"]
        assert item["answerable"] == (item["type"] != "unanswerable"), item["id"]


@pytest.mark.parametrize("item", _items(), ids=lambda item: item["id"])
def test_evidence_on_cited_page(item, corpus_pages):
    for expected, evidence in zip(item["expected"], item["evidence"]):
        pages = corpus_pages[expected["source"]]
        assert 1 <= expected["page"] <= len(pages)
        assert _norm(evidence) in pages[expected["page"] - 1], (
            f"{item['id']}: evidence not found on {expected['source']} "
            f"page {expected['page']}"
        )
