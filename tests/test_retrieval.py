import pytest

from cyberguard_rag.evaluation.retrieval_eval import normalize, score_question, summarize
from cyberguard_rag.indexing.store import open_client
from cyberguard_rag.retrieval.retriever import RetrievedChunk, Retriever, build_filter
from cyberguard_rag.settings import CHROMA_DIR
from cyberguard_rag.strategies import STRATEGIES

# ---------------------------------------------------------------------------
# Filters and scoring (no index needed)
# ---------------------------------------------------------------------------


def test_build_filter():
    assert build_filter() is None
    assert build_filter(sources=["a.pdf"]) == {"source": {"$in": ["a.pdf"]}}
    assert build_filter(include_toc=False) == {"chunk_type": {"$ne": "toc"}}
    assert build_filter(["a.pdf"], include_toc=False) == {
        "$and": [{"source": {"$in": ["a.pdf"]}}, {"chunk_type": {"$ne": "toc"}}]
    }


def test_normalize_ignores_formatting():
    assert normalize("( B) Conspicuous posting\n• of the notice") == normalize(
        "(B) Conspicuous posting of the notice"
    )


def _chunk(chunk_id, text, source="P/a.pdf", page=1, score=0.5):
    return RetrievedChunk(chunk_id, text, score, {"source": source, "page": page, "chunk_type": "text"})


ITEM_SINGLE = {"id": "q1", "type": "single_fact", "answerable": True,
               "expected": [{"source": "P/a.pdf", "page": 2}],
               "evidence": ["Accounts must be disabled after 90 days."]}
ITEM_MULTI = {"id": "q2", "type": "multi_doc", "answerable": True,
              "expected": [{"source": "P/a.pdf", "page": 1}, {"source": "P/b.pdf", "page": 3}],
              "evidence": ["Logs are kept one year.", "Two backups are stored off-site."]}
ITEM_NONE = {"id": "q3", "type": "unanswerable", "answerable": False, "expected": [], "evidence": []}


def test_score_question_answer_in_chunk_vs_page_match():
    retrieved = [
        _chunk("c1", "Unrelated text.", page=2, score=0.7),  # right page, no answer
        _chunk("c2", "Rule: accounts must be disabled after 90 days.", page=2, score=0.6),
    ]
    result = score_question(ITEM_SINGLE, retrieved)
    assert result.page_rank == 1
    assert result.rank == 2
    assert result.top1_score == 0.7


def test_score_question_multi_needs_all_evidence():
    only_first = [_chunk("c1", "Logs are kept one year.")]
    assert score_question(ITEM_MULTI, only_first).rank is None

    both = [
        _chunk("c1", "Logs are kept one year."),
        _chunk("c2", "Filler."),
        _chunk("c3", "Two backups are stored off-site.", source="P/b.pdf", page=3),
    ]
    assert score_question(ITEM_MULTI, both).rank == 3


def test_summarize_metrics():
    results = [
        score_question(ITEM_SINGLE, [_chunk("c", "accounts must be disabled after 90 days", page=2)]),
        score_question(ITEM_MULTI, [_chunk("c", "nothing relevant")]),
        score_question(ITEM_NONE, [_chunk("c", "anything", score=0.3)]),
    ]
    summary = summarize(results)
    assert summary["answerable_questions"] == 2
    assert summary["R@1"] == summary["R@5"] == 0.5
    assert summary["MRR"] == 0.5
    assert summary["top1_score"]["unanswerable_max"] == 0.3


# ---------------------------------------------------------------------------
# Retriever against the real index and embedding model
# ---------------------------------------------------------------------------

built = CHROMA_DIR.exists() and set(STRATEGIES) <= {
    c.name for c in open_client(CHROMA_DIR).list_collections()
}
real_index = pytest.mark.skipif(not built, reason="index not built (scripts/build_index.py all)")


@pytest.fixture(scope="module")
def retriever():
    return Retriever(strategy="semantic_adjusted_v2")


@real_index
def test_retrieve_returns_k_sorted_with_metadata(retriever):
    hits = retriever.retrieve("How long must audit logs be retained?", k=5)
    assert len(hits) == 5
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    assert all(h.source.endswith(".pdf") and isinstance(h.page, int) for h in hits)
    assert any("log" in h.source for h in hits[:3])


@real_index
def test_retrieve_source_filter(retriever):
    source = "Network_Security/firewall-policy.pdf"
    hits = retriever.retrieve("password rules", k=3, sources=[source])
    assert hits and all(h.source == source for h in hits)


@real_index
def test_retrieve_can_exclude_toc(retriever):
    question = "Does the firewall policy have a section on change management?"
    assert any(h.chunk_type == "toc" for h in retriever.retrieve(question, k=10))
    assert all(h.chunk_type != "toc" for h in retriever.retrieve(question, k=10, include_toc=False))


@real_index
def test_retrieve_rejects_bad_input(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")
    with pytest.raises(ValueError):
        retriever.retrieve("question", k=0)
