import pytest

from cyberguard_rag.generation.quotes import (
    best_quote,
    quotes_for_sources,
    shorten,
    split_sentences,
    statements_citing,
)
from cyberguard_rag.settings import EMBEDDING_MODEL

CHUNK = (
    "Company X reserves the right to notify the appropriate law enforcement authorities.\n"
    "System Privilege Review - The system privileges granted to every user must be\n"
    "reevaluated by the user's immediate manager every three months to determine whether\n"
    "they are still needed. Violations - Any employee found to have violated this policy\n"
    "may be subject to disciplinary action."
)


@pytest.fixture(scope="module")
def embedder():
    """The project's real embedding model, the same one used for the index."""
    from cyberguard_rag.indexing.embedder import get_embedder

    return get_embedder(EMBEDDING_MODEL)


def test_split_sentences_joins_wrapped_lines():
    sentences = split_sentences(CHUNK)
    assert len(sentences) == 3
    assert sentences[1].startswith("System Privilege Review") and "every three months" in sentences[1]


def test_citation_after_period_attaches_to_previous_sentence():
    # Regression: "... months. [1]" used to yield an empty statement.
    answer = "Managers must review privileges every three months. [1] Violations lead to discipline [2]."
    assert statements_citing(answer, 1) == "Managers must review privileges every three months."
    assert statements_citing(answer, 2).startswith("Violations lead to discipline")


def test_best_quote_picks_supporting_sentence_verbatim(embedder):
    quote = best_quote(embedder, "Managers re-check privileges every three months.", CHUNK)
    assert "every three months" in quote
    assert quote in " ".join(CHUNK.split())  # verbatim (line breaks joined)


def test_non_english_answer_uses_search_query(embedder):
    quotes = quotes_for_sources(
        embedder,
        answer="Les privilèges doivent être réévalués tous les trois mois [1].",
        search_query="How often must system privileges be reevaluated?",
        cited=[(1, CHUNK)],
    )
    assert "every three months" in quotes[1]


def test_shorten_cuts_at_word_boundary():
    assert shorten("word " * 100, max_chars=20).endswith(" …")
    assert shorten("short", max_chars=20) == "short"
