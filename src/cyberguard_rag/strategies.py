"""Chunking strategies and the chunk file each one writes (in CHUNKS_DIR)."""

STRATEGY_FILES = {
    "fixed_size": "chunks.jsonl",
    "structure_aware": "chunks_structure_aware.jsonl",
    "semantic": "chunk_semantic.jsonl",
    "semantic_adjusted": "chunk_semantic_adjusted.jsonl",
    "semantic_adjusted_v2": "chunk_semantic_adjusted_2.jsonl",
}

STRATEGIES = list(STRATEGY_FILES)
