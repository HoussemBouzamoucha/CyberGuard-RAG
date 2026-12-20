"""
Stage 6: retrieval.

Embed the question with the same model that built the index, then ask Chroma
for the top-k most similar chunks (cosine similarity), optionally filtered by
metadata (e.g. restrict to some source documents, or exclude TOC chunks).
"""

from dataclasses import dataclass, field
from typing import Any

from cyberguard_rag.indexing.embedder import get_embedder
from cyberguard_rag.indexing.store import open_client, open_collection
from cyberguard_rag.settings import CHROMA_DIR, CHUNKING_STRATEGY, EMBEDDING_MODEL


@dataclass
class RetrievedChunk:
    id: str
    text: str
    score: float  # cosine similarity: 1.0 = same meaning, ~0 = unrelated
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "")

    @property
    def page(self) -> int | None:
        return self.metadata.get("page")

    @property
    def chunk_type(self) -> str:
        return self.metadata.get("chunk_type", "text")


def build_filter(
    sources: list[str] | None = None, include_toc: bool = True
) -> dict[str, Any] | None:
    """Translate retrieval options into a Chroma `where` filter."""
    conditions: list[dict[str, Any]] = []
    if sources:
        conditions.append({"source": {"$in": list(sources)}})
    if not include_toc:
        conditions.append({"chunk_type": {"$ne": "toc"}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class Retriever:
    def __init__(
        self,
        strategy: str = CHUNKING_STRATEGY,
        embedding_model: str = EMBEDDING_MODEL,
        chroma_dir=CHROMA_DIR,
    ):
        self.strategy = strategy
        self.embedder = get_embedder(embedding_model)
        self.collection = open_collection(open_client(chroma_dir), strategy, embedding_model)

    def list_sources(self) -> list[str]:
        """Every source document in this collection, sorted."""
        metadatas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({meta["source"] for meta in metadatas if meta.get("source")})

    def retrieve(
        self,
        question: str,
        k: int = 5,
        sources: list[str] | None = None,
        include_toc: bool = True,
    ) -> list[RetrievedChunk]:
        """Return the k chunks most similar to `question`, best first."""
        question = question.strip()
        if not question:
            raise ValueError("question is empty")
        if k < 1:
            raise ValueError("k must be at least 1")

        result = self.collection.query(
            query_embeddings=self.embedder.embed_query(question),
            n_results=min(k, self.collection.count()),
            where=build_filter(sources, include_toc),
            include=["documents", "metadatas", "distances"],
        )

        return [
            RetrievedChunk(id=chunk_id, text=text, score=1.0 - distance, metadata=metadata)
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]
