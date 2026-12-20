import json

import pytest

from cyberguard_rag.indexing.store import (
    build_collection,
    load_chunks,
    open_client,
    open_collection,
    to_metadata,
)
from cyberguard_rag.paths import CHUNKS_DIR, EVAL_DATASETS_DIR
from cyberguard_rag.settings import CHROMA_DIR, EMBEDDING_MODEL
from cyberguard_rag.strategies import STRATEGIES, STRATEGY_FILES


@pytest.fixture(scope="module")
def embedder():
    """The project's real embedding model (Sentence Transformers)."""
    from cyberguard_rag.indexing.embedder import get_embedder

    return get_embedder(EMBEDDING_MODEL)


CHUNKS = [
    {"id": "d1_p1_c0", "doc_id": "d1", "source": "A/a.pdf", "page": 1, "subpath": None,
     "chunk_type": "text", "text": "User passwords must be changed every 90 days."},
    {"id": "d1_p2_c0", "doc_id": "d1", "source": "A/a.pdf", "page": 2, "subpath": None,
     "chunk_type": "toc", "text": "| Section | Page |"},
    {"id": "d2_p1_c0", "doc_id": "d2", "source": "B/b.pdf", "page": 1, "subpath": "x",
     "chunk_type": "text", "text": "Firewall rules must be reviewed every quarter by the network team."},
]


def test_to_metadata_keeps_scalars_drops_null_id_text():
    meta = to_metadata(CHUNKS[0])
    assert meta == {"doc_id": "d1", "source": "A/a.pdf", "page": 1, "chunk_type": "text"}


def test_build_collection_roundtrip(tmp_path, embedder):
    client = open_client(tmp_path)
    collection = build_collection(client, "demo", CHUNKS, embedder)

    assert collection.count() == 3
    assert collection.configuration_json["hnsw"]["space"] == "cosine"
    assert collection.metadata["embedding_model"] == EMBEDDING_MODEL

    stored = collection.get(ids=["d2_p1_c0"], include=["documents", "metadatas"])
    assert stored["documents"] == ["Firewall rules must be reviewed every quarter by the network team."]
    assert stored["metadatas"][0]["subpath"] == "x"
    assert stored["metadatas"][0]["page"] == 1

    query = embedder.embed_query("How often are firewall rules reviewed?")
    hit = collection.query(query_embeddings=query, n_results=1)
    assert hit["ids"] == [["d2_p1_c0"]]

    toc_only = collection.query(query_embeddings=query, n_results=3, where={"chunk_type": "toc"})
    assert toc_only["ids"] == [["d1_p2_c0"]]


def test_rebuild_replaces_instead_of_appending(tmp_path, embedder):
    client = open_client(tmp_path)
    build_collection(client, "demo", CHUNKS, embedder)
    collection = build_collection(client, "demo", CHUNKS[:1], embedder)
    assert collection.count() == 1


def test_duplicate_ids_rejected(tmp_path, embedder):
    with pytest.raises(ValueError, match="Duplicate"):
        build_collection(open_client(tmp_path), "demo", [CHUNKS[0], CHUNKS[0]], embedder)


def test_open_collection_rejects_other_model(tmp_path, embedder):
    client = open_client(tmp_path)
    build_collection(client, "demo", CHUNKS, embedder)
    assert open_collection(client, "demo", EMBEDDING_MODEL).count() == 3
    with pytest.raises(ValueError, match="built with"):
        open_collection(client, "demo", "another-model")


# ---------------------------------------------------------------------------
# Integration: the real index (run scripts/build_index.py all first).
# ---------------------------------------------------------------------------

def _built_strategies() -> set[str]:
    if not CHROMA_DIR.exists():
        return set()
    return {collection.name for collection in open_client(CHROMA_DIR).list_collections()}


real_index = pytest.mark.skipif(
    not set(STRATEGIES) <= _built_strategies(),
    reason="index not built (python scripts/build_index.py all)",
)


@real_index
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_real_index_matches_chunk_file(strategy):
    collection = open_collection(open_client(CHROMA_DIR), strategy, EMBEDDING_MODEL)
    chunks = load_chunks(CHUNKS_DIR / STRATEGY_FILES[strategy])
    assert collection.count() == len(chunks)

    sample = chunks[len(chunks) // 2]
    stored = collection.get(ids=[sample["id"]], include=["documents", "metadatas"])
    assert stored["documents"] == [sample["text"]]
    assert stored["metadatas"][0]["source"] == sample["source"]
    assert stored["metadatas"][0]["page"] == sample["page"]


@real_index
def test_real_index_answers_a_known_question(embedder):
    with (EVAL_DATASETS_DIR / "retrieval_eval_v1.jsonl").open(encoding="utf-8") as f:
        item = next(json.loads(line) for line in f if json.loads(line)["id"] == "q001")
    expected = item["expected"][0]

    collection = open_collection(open_client(CHROMA_DIR), "semantic_adjusted_v2", EMBEDDING_MODEL)
    query = embedder.embed_query(item["question"])
    hits = collection.query(query_embeddings=query, n_results=5, include=["metadatas"])

    assert any(
        meta["source"] == expected["source"] and meta["page"] == expected["page"]
        for meta in hits["metadatas"][0]
    )
