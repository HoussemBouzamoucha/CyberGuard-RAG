"""
Runtime settings, read from environment variables (and a .env file at the
project root, if present). See config/settings.example.env.
"""

import os

from dotenv import load_dotenv

from cyberguard_rag.paths import INDEX_DIR, PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")


def _env(*names: str, default: str | None = None) -> str | None:
    """First variable that is set, trying each name as given, upper- and lower-cased."""
    for name in names:
        for candidate in (name, name.upper(), name.lower()):
            value = os.getenv(candidate)
            if value:
                return value
    return default


# Retrieval
EMBEDDING_MODEL = _env("EMBEDDING_MODEL", default="all-MiniLM-L6-v2")
CHUNKING_STRATEGY = _env("CHUNKING_STRATEGY", default="semantic_adjusted_v2")
CHROMA_DIR = INDEX_DIR / "chroma"
TOP_K = int(_env("TOP_K", default="5"))
# Below this top-1 similarity the corpus is assumed not to cover the question
# (from the retrieval eval: answerable >= 0.48, unanswerable <= 0.43 for v2).
MIN_RELEVANCE = float(_env("MIN_RELEVANCE", default="0.45"))
# Rewrite questions into standalone English search queries (translation, follow-ups).
REWRITE_QUERIES = _env("REWRITE_QUERIES", default="true").lower() in ("1", "true", "yes")

# Generation (Groq)
GROQ_API_KEY = _env("GROQ_API_KEY", "LLM_API_KEY")
LLM_MODEL = _env("LLM_MODEL", default="openai/gpt-oss-120b")
# Tried in order when the main model hits Groq's rate limit (comma-separated).
LLM_FALLBACK_MODELS = [
    model.strip()
    for model in _env("LLM_FALLBACK_MODELS", default="openai/gpt-oss-20b,qwen/qwen3.8-27b").split(",")
    if model.strip()
]
