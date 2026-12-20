"""
Build and open the Chroma vector store.

One collection per chunking strategy, named after the strategy. Each record
stores the chunk id, its embedding, its text and every other chunk field as
metadata (source, page, domain, chunk_type, ...), so new chunk fields are
indexed without code changes.
"""

import json
from pathlib import Path
from typing import Any, Protocol

import chromadb
import numpy as np

from cyberguard_rag.paths import CHUNKS_DIR
from cyberguard_rag.strategies import STRATEGY_FILES

BATCH_SIZE = 256


class SupportsEmbed(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...


def load_chunks(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Every field except id/text; Chroma only accepts non-null scalars."""
    return {
        key: value
        for key, value in chunk.items()
        if key not in ("id", "text")
        and value is not None
        and isinstance(value, (str, int, float, bool))
    }


def open_client(path: Path) -> chromadb.ClientAPI:
    path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(path))


def build_collection(
    client: chromadb.ClientAPI,
    name: str,
    chunks: list[dict[str, Any]],
    embedder: SupportsEmbed,
    extra_metadata: dict[str, Any] | None = None,
) -> chromadb.Collection:
    """(Re)create collection `name` from `chunks`. Existing data is replaced."""
    ids = [chunk["id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate chunk ids in collection '{name}'")

    if name in {collection.name for collection in client.list_collections()}:
        client.delete_collection(name)

    collection = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={
            "embedding_model": embedder.model_name,
            "chunk_count": len(chunks),
            **(extra_metadata or {}),
        },
        # We always pass our own vectors; never let Chroma embed silently
        # with its default model.
        embedding_function=None,
    )

    for start in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        texts = [chunk["text"] for chunk in batch]
        collection.add(
            ids=[chunk["id"] for chunk in batch],
            embeddings=embedder.embed_documents(texts),
            documents=texts,
            metadatas=[to_metadata(chunk) for chunk in batch],
        )

    return collection


def build_strategy_index(
    client: chromadb.ClientAPI,
    strategy: str,
    embedder: SupportsEmbed,
    chunks_dir: Path = CHUNKS_DIR,
) -> chromadb.Collection:
    chunk_file = chunks_dir / STRATEGY_FILES[strategy]
    chunks = load_chunks(chunk_file)
    return build_collection(
        client,
        strategy,
        chunks,
        embedder,
        extra_metadata={"chunking_strategy": strategy, "chunk_file": chunk_file.name},
    )


def open_collection(
    client: chromadb.ClientAPI, strategy: str, embedding_model: str
) -> chromadb.Collection:
    """Open an index, refusing one built with a different embedding model."""
    collection = client.get_collection(strategy, embedding_function=None)
    built_with = (collection.metadata or {}).get("embedding_model")
    if built_with != embedding_model:
        raise ValueError(
            f"Collection '{strategy}' was built with '{built_with}', but "
            f"'{embedding_model}' is configured. Rebuild the index "
            f"(scripts/build_index.py) or change EMBEDDING_MODEL."
        )
    return collection
