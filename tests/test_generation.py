import pytest

from cyberguard_rag.generation.prompt import (
    NOT_FOUND_MARKER,
    SYSTEM_PROMPT,
    build_messages,
    cited_numbers,
    normalize_citations,
)
from cyberguard_rag.generation.query import build_rewrite_messages, clean_query
from cyberguard_rag.retrieval.retriever import RetrievedChunk
from cyberguard_rag.settings import GROQ_API_KEY

CHUNKS = [
    RetrievedChunk("a", "Logs must be retained for at least one year.", 0.7,
                   {"source": "Operations/log.pdf", "page": 3, "chunk_type": "text"}),
    RetrievedChunk("b", "| Section | Page |\n|---|---|\n| Purpose | 1 |", 0.5,
                   {"source": "Operations/log.pdf", "page": 1, "chunk_type": "toc"}),
]

# ---------------------------------------------------------------------------
# Prompt construction and citation parsing
# ---------------------------------------------------------------------------


def test_build_messages_numbers_sources_and_keeps_question():
    messages = build_messages("How long are logs kept?", CHUNKS)
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = messages[-1]["content"]
    assert "[1] Operations/log.pdf, page 3\nLogs must be retained" in user
    assert "[2] Operations/log.pdf, page 1 (table of contents)" in user
    assert user.endswith("Question: How long are logs kept?")


def test_build_messages_includes_only_recent_history():
    history = [(f"q{i}", f"a{i}") for i in range(5)]
    messages = build_messages("next?", CHUNKS, history)
    contents = [m["content"] for m in messages[1:-1]]
    assert contents == ["q2", "a2", "q3", "a3", "q4", "a4"]


def test_citations_parsed_in_order_ignoring_invalid():
    assert cited_numbers("A [2], B [1][2], C [9].", n_sources=5) == [2, 1]


def test_alternative_citation_style_normalized():
    text = normalize_citations("Stop using it.【2†L1-L4】【3†L2-L5】")
    assert text == "Stop using it.[2][3]"
    assert cited_numbers(text, 5) == [2, 3]
    # Bare variant seen in a real answer: "approved by the CISO【1】."
    assert normalize_citations("approved by the CISO【1】.") == "approved by the CISO[1]."


def test_rewrite_messages_and_cleanup():
    messages = build_rewrite_messages("et pour les mots de passe ?", [("Logs?", "One year [1].")])
    assert "User: Logs?\nAssistant: One year [1]." in messages[1]["content"]
    assert messages[1]["content"].endswith("Latest question: et pour les mots de passe ?")
    assert clean_query('\n  "How long are logs kept?"\nextra', "fallback") == "How long are logs kept?"
    assert clean_query("   ", "fallback") == "fallback"


# ---------------------------------------------------------------------------
# Full pipeline with the real index and Groq (needs GROQ_API_KEY in .env)
# ---------------------------------------------------------------------------

live = pytest.mark.skipif(not GROQ_API_KEY, reason="GROQ_API_KEY not set")


@pytest.fixture(scope="module")
def pipeline():
    from cyberguard_rag.pipeline import RAGPipeline

    return RAGPipeline()


@live
def test_answers_with_correct_citation(pipeline):
    result = pipeline.answer("How long must audit logs be retained?")
    assert not result.insufficient
    assert "year" in result.answer.lower()
    assert any(s.source == "Operations/log-management-and-monitoring-policy.pdf" for s in result.sources)
    assert NOT_FOUND_MARKER not in result.answer


@live
def test_unanswerable_question_is_flagged(pipeline):
    result = pipeline.answer("Will the company pay the ransom if we are hit by ransomware?")
    assert result.insufficient
    assert not result.sources


@live
def test_french_question_is_translated_for_search(pipeline):
    result = pipeline.answer("Combien de temps faut-il conserver les journaux d'audit ?")
    assert not result.insufficient
    assert result.search_query != result.question  # translated before retrieval
    assert any("log-management" in s.source for s in result.sources)


@live
def test_follow_up_uses_conversation(pipeline):
    first = pipeline.answer("How long must audit logs be retained?")
    follow_up = pipeline.answer(
        "And how many backup copies must be stored off-site?",
        history=[(first.question, first.answer)],
    )
    assert not follow_up.insufficient
    assert any("backup-and-recovery" in s.source for s in follow_up.sources)
