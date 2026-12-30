"""
HTTP API for the CyberGuard RAG pipeline (used when the RAG runs as a service,
e.g. the Docker image consumed by the Agentic RAG project).

    uvicorn api:app --host 0.0.0.0 --port 8000

Endpoints:
    GET  /health     liveness + which index is loaded
    GET  /sources    every document in the corpus
    POST /retrieve   top-k chunks for a query (no LLM call, no API key needed)
    POST /answer     the full classic RAG answer with cited sources + token usage
"""

import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from chromadb.errors import NotFoundError  # noqa: E402

from cyberguard_rag.generation.llm import GroqLLM, LLMUnavailableError  # noqa: E402
from cyberguard_rag.indexing.embedder import get_embedder  # noqa: E402
from cyberguard_rag.indexing.store import build_strategy_index, open_client  # noqa: E402
from cyberguard_rag.pipeline import RAGPipeline  # noqa: E402
from cyberguard_rag.retrieval.retriever import Retriever  # noqa: E402
from cyberguard_rag.settings import (  # noqa: E402
    CHROMA_DIR,
    CHUNKING_STRATEGY,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    TOP_K,
)

state: dict = {}
# One pipeline is shared; the lock keeps the per-request token deltas exact.
answer_lock = threading.Lock()


def load_retriever() -> Retriever:
    try:
        return Retriever(CHUNKING_STRATEGY)
    except (NotFoundError, ValueError):
        # Index not built yet (the Docker image builds it, a fresh clone does not).
        build_strategy_index(
            open_client(CHROMA_DIR), CHUNKING_STRATEGY, get_embedder(EMBEDDING_MODEL)
        )
        return Retriever(CHUNKING_STRATEGY)


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["retriever"] = load_retriever()
    state["pipeline"] = None
    if GROQ_API_KEY:
        state["pipeline"] = RAGPipeline(retriever=state["retriever"], llm=GroqLLM())
    yield
    state.clear()


app = FastAPI(title="CyberGuard RAG", version="1.0.0", lifespan=lifespan)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=TOP_K, ge=1, le=20)
    sources: list[str] | None = None


class AnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[tuple[str, str]] | None = None
    k: int | None = Field(default=None, ge=1, le=20)
    sources: list[str] | None = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "strategy": CHUNKING_STRATEGY,
        "embedding_model": EMBEDDING_MODEL,
        "chunks": state["retriever"].collection.count(),
        "answer_enabled": state["pipeline"] is not None,
    }


@app.get("/sources")
def sources() -> list[str]:
    return state["retriever"].list_sources()


@app.post("/retrieve")
def retrieve(request: RetrieveRequest) -> dict:
    started = time.perf_counter()
    chunks = state["retriever"].retrieve(request.query, k=request.k, sources=request.sources)
    return {
        "query": request.query,
        "seconds": round(time.perf_counter() - started, 3),
        "chunks": [
            {
                "id": c.id,
                "text": c.text,
                "score": round(c.score, 4),
                "source": c.source,
                "page": c.page,
                "chunk_type": c.chunk_type,
                "domain": c.metadata.get("domain"),
            }
            for c in chunks
        ],
    }


@app.post("/answer")
def answer(request: AnswerRequest) -> dict:
    pipeline: RAGPipeline | None = state["pipeline"]
    if pipeline is None:
        raise HTTPException(503, "GROQ_API_KEY is not set: /answer is disabled, /retrieve works.")
    llm = pipeline.llm
    with answer_lock:
        before = (llm.calls, llm.prompt_tokens, llm.completion_tokens)
        started = time.perf_counter()
        try:
            result = pipeline.answer(
                request.question, history=request.history, sources=request.sources, k=request.k
            )
        except LLMUnavailableError as error:
            raise HTTPException(429, str(error)) from error
        seconds = time.perf_counter() - started
        usage = {
            "llm_calls": llm.calls - before[0],
            "prompt_tokens": llm.prompt_tokens - before[1],
            "completion_tokens": llm.completion_tokens - before[2],
        }
    body = asdict(result)
    body["chunks"] = [
        {"text": c.text, "score": round(c.score, 4), "source": c.source, "page": c.page}
        for c in result.chunks
    ]
    body["seconds"] = round(seconds, 3)
    body["usage"] = usage
    return body
