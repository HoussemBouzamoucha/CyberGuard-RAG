"""
The full RAG pipeline: retrieve -> build prompt -> generate -> cite sources.

    pipeline = RAGPipeline()
    result = pipeline.answer("How long must logs be kept?")
    print(result.answer, result.sources)
"""

import time
from dataclasses import dataclass, field

from cyberguard_rag.generation.llm import GroqLLM
from cyberguard_rag.generation.prompt import (
    NOT_FOUND_MARKER,
    build_messages,
    cited_numbers,
    normalize_citations,
)
from cyberguard_rag.generation.query import build_rewrite_messages, clean_query, needs_rewrite
from cyberguard_rag.generation.quotes import quotes_for_sources
from cyberguard_rag.retrieval.retriever import RetrievedChunk, Retriever
from cyberguard_rag.settings import MIN_RELEVANCE, REWRITE_QUERIES, TOP_K

INSUFFICIENT_MESSAGE = (
    "The policy documents do not contain enough information to answer this question."
)


@dataclass
class Source:
    number: int  # the [n] used in the answer
    source: str
    page: int | None
    chunk_type: str
    quote: str = ""  # verbatim supporting sentence from the chunk (empty for TOC chunks)


@dataclass
class RAGAnswer:
    question: str
    search_query: str  # what was actually sent to retrieval
    answer: str
    insufficient: bool  # True when the corpus cannot answer the question
    reason: str  # "answered", "low_relevance" or "llm_not_found"
    sources: list[Source] = field(default_factory=list)  # the cited chunks
    chunks: list[RetrievedChunk] = field(default_factory=list)  # all retrieved (diagnostics)
    retrieval_seconds: float = 0.0  # includes query rewriting
    generation_seconds: float = 0.0
    model: str = ""  # LLM that produced the answer (may be a fallback model)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever | None = None,
        llm: GroqLLM | None = None,
        k: int = TOP_K,
        min_relevance: float = MIN_RELEVANCE,
        rewrite_queries: bool = REWRITE_QUERIES,
    ):
        self.retriever = retriever or Retriever()
        self.llm = llm or GroqLLM()
        self.k = k
        self.min_relevance = min_relevance
        self.rewrite_queries = rewrite_queries

    def search_query(self, question: str, history: list[tuple[str, str]] | None = None) -> str:
        """Standalone English query for retrieval (see generation/query.py)."""
        if not self.rewrite_queries or not needs_rewrite(question, history):
            return question
        rewritten = self.llm.complete(build_rewrite_messages(question, history))
        return clean_query(rewritten, fallback=question)

    def answer(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
        sources: list[str] | None = None,
        k: int | None = None,
    ) -> RAGAnswer:
        """
        history: previous (question, answer) pairs, for follow-up questions.
        sources: restrict retrieval to these documents (None = whole corpus).
        k: chunks to retrieve (None = the pipeline default).
        """
        started = time.perf_counter()
        search_query = self.search_query(question, history)
        chunks = self.retriever.retrieve(search_query, k=k or self.k, sources=sources)
        retrieval_seconds = time.perf_counter() - started

        # Nothing relevant enough was found: do not ask the LLM to improvise.
        if not chunks or chunks[0].score < self.min_relevance:
            return RAGAnswer(
                question=question,
                search_query=search_query,
                answer=INSUFFICIENT_MESSAGE,
                insufficient=True,
                reason="low_relevance",
                chunks=chunks,
                retrieval_seconds=retrieval_seconds,
            )

        started = time.perf_counter()
        text = normalize_citations(self.llm.complete(build_messages(question, chunks, history)))
        generation_seconds = time.perf_counter() - started

        if text.startswith(NOT_FOUND_MARKER):
            detail = text[len(NOT_FOUND_MARKER):].strip()
            return RAGAnswer(
                question=question,
                search_query=search_query,
                answer=f"{INSUFFICIENT_MESSAGE} {detail}".strip(),
                insufficient=True,
                reason="llm_not_found",
                chunks=chunks,
                retrieval_seconds=retrieval_seconds,
                generation_seconds=generation_seconds,
                model=self.llm.last_model,
            )

        numbers = cited_numbers(text, len(chunks))
        quotes = quotes_for_sources(
            self.retriever.embedder,
            text,
            search_query,
            [(n, chunks[n - 1].text) for n in numbers if chunks[n - 1].chunk_type != "toc"],
        )
        cited = [
            Source(
                n,
                chunks[n - 1].source,
                chunks[n - 1].page,
                chunks[n - 1].chunk_type,
                quote=quotes.get(n, ""),
            )
            for n in numbers
        ]
        return RAGAnswer(
            question=question,
            search_query=search_query,
            answer=text,
            insufficient=False,
            reason="answered",
            sources=cited,
            chunks=chunks,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            model=self.llm.last_model,
        )
