"""
Sentence-embedding model wrapper.

The same Embedder must be used for chunks (at indexing time) and for
questions (at retrieval time): vectors from different models are not
comparable. The model name is therefore stored on every collection.

Some retrieval models are trained asymmetrically: questions get an
instruction prefix, passages do not. Use embed_documents() for chunks and
embed_query() for questions so each model gets the input it expects.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

# Prefix added to questions (not to passages), per model.
QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.query_prefix = QUERY_PREFIXES.get(model_name, "")
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        return self._model.get_embedding_dimension()

    @property
    def max_tokens(self) -> int:
        """Input beyond this many tokens is truncated before embedding."""
        return self._model.max_seq_length

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=True)["input_ids"])

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        # Unit-length vectors: cosine similarity becomes a plain dot product.
        return self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self._encode(texts, batch_size)

    def embed_query(self, question: str) -> np.ndarray:
        """Embed one question; returns shape (1, dimension)."""
        return self._encode([self.query_prefix + question], batch_size=1)


@lru_cache(maxsize=4)
def get_embedder(model_name: str) -> Embedder:
    """Load each model once per process."""
    return Embedder(model_name)
