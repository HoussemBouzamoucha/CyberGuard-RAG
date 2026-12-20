"""
CyberGuard RAG - Streamlit interface.

    streamlit run app.py

Ask questions about the cybersecurity policy corpus; each answer shows its
cited sources (document, page, verbatim quote). A diagnostic mode shows the
retrieved chunks and their similarity scores. The conversation is kept for
the session, so follow-up questions work.
"""

import sys
from pathlib import Path

import streamlit as st
from chromadb.errors import NotFoundError
from groq import AuthenticationError

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cyberguard_rag import settings as app_settings  # noqa: E402
from cyberguard_rag.generation.llm import GroqLLM, LLMUnavailableError  # noqa: E402
from cyberguard_rag.indexing.embedder import get_embedder  # noqa: E402
from cyberguard_rag.indexing.store import build_strategy_index, open_client  # noqa: E402
from cyberguard_rag.pipeline import RAGAnswer, RAGPipeline  # noqa: E402
from cyberguard_rag.retrieval.retriever import Retriever  # noqa: E402
from cyberguard_rag.settings import (  # noqa: E402
    CHROMA_DIR,
    CHUNKING_STRATEGY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MIN_RELEVANCE,
    TOP_K,
)
from cyberguard_rag.strategies import STRATEGIES  # noqa: E402

st.set_page_config(page_title="CyberGuard RAG", page_icon="🛡️", layout="wide")

EXAMPLES = [
    "Who must approve remote access for an outside contractor?",
    "What must I do if I think my laptop has a virus?",
    "Combien de temps faut-il conserver les journaux d'audit ?",
    "What is our policy on generative AI tools?",
]


# ---------------------------------------------------------------------------
# Cached resources (loaded once per server process)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading the embedding model and the index...")
def load_retriever(strategy: str) -> Retriever:
    try:
        return Retriever(strategy=strategy)
    except NotFoundError:
        # Fresh clone / Codespace / cloud deploy: the index is not in git.
        # Build this strategy's collection from the committed chunk file.
        with st.spinner(
            f"First start: building the '{strategy}' index from the chunks "
            "(downloads the embedding model, about 1 minute)..."
        ):
            build_strategy_index(open_client(CHROMA_DIR), strategy, get_embedder(EMBEDDING_MODEL))
        return Retriever(strategy=strategy)


@st.cache_resource(show_spinner=False)
def load_llm(api_key: str) -> GroqLLM:
    return GroqLLM(api_key=api_key)


def get_pipeline(strategy: str, api_key: str) -> RAGPipeline:
    return RAGPipeline(retriever=load_retriever(strategy), llm=load_llm(api_key))


def secrets_api_key() -> str | None:
    """GROQ_API_KEY from Streamlit secrets (.streamlit/secrets.toml or the cloud settings)."""
    try:
        return st.secrets.get("GROQ_API_KEY") or None
    except Exception:  # no secrets file at all
        return None


def resolve_api_key() -> tuple[str | None, str]:
    """
    The Groq key and where it came from, in priority order:
    key typed in the sidebar (this session only) > Streamlit secrets > .env / environment.
    """
    typed = st.session_state.get("typed_api_key", "").strip()
    if typed:
        return typed, "entered in this session"
    from_secrets = secrets_api_key()
    if from_secrets:
        return from_secrets, "Streamlit secrets"
    if app_settings.GROQ_API_KEY:
        return app_settings.GROQ_API_KEY, ".env file"
    return None, ""


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def md(text: str) -> str:
    """Escape '$' so amounts like $100 are not rendered as LaTeX."""
    return text.replace("$", "\\$")


def render_answer(result: RAGAnswer, show_chunks: bool) -> None:
    if result.insufficient:
        st.warning(md(result.answer), icon="📭")
    else:
        st.markdown(md(result.answer))

    if result.sources:
        with st.expander(f"Sources ({len(result.sources)})", expanded=True):
            for source in result.sources:
                kind = " · table of contents" if source.chunk_type == "toc" else ""
                st.markdown(f"**[{source.number}]** `{source.source}` · page {source.page}{kind}")
                if source.quote:
                    st.markdown(f"> {md(source.quote)}")

    details = [f"retrieval {result.retrieval_seconds:.2f}s"]
    if result.generation_seconds:
        details.append(f"generation {result.generation_seconds:.2f}s")
    if result.model:
        details.append(f"model `{result.model}`")
    if result.reason == "low_relevance":
        details.append(f"best match below {MIN_RELEVANCE:.2f}, LLM not called")
    if result.search_query != result.question:
        details.append(f"searched for: *{md(result.search_query)}*")
    st.caption(" · ".join(details))

    if show_chunks and result.chunks:
        with st.expander(f"Diagnostic: {len(result.chunks)} retrieved chunks"):
            for number, chunk in enumerate(result.chunks, 1):
                st.markdown(
                    f"**[{number}]** score **{chunk.score:.3f}** · `{chunk.source}` · "
                    f"page {chunk.page} · {chunk.chunk_type} · `{chunk.id}`"
                )
                st.text(chunk.text)


# ---------------------------------------------------------------------------
# Startup checks
# ---------------------------------------------------------------------------

st.title("🛡️ CyberGuard RAG")
st.caption(
    "Ask questions about the company's cybersecurity policies. Answers come only from the "
    "policy documents, with their sources."
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Groq API key")
    api_key, key_origin = resolve_api_key()
    if api_key and key_origin != "entered in this session":
        st.success(f"Key loaded from {key_origin}.", icon="🔑")
        with st.expander("Use another key"):
            st.text_input("Groq API key", type="password", key="typed_api_key",
                          placeholder="gsk_...", help="Kept only for this browser session.")
    else:
        st.text_input(
            "Groq API key",
            type="password",
            key="typed_api_key",
            placeholder="gsk_...",
            help="Kept only for this browser session, never saved. To set it permanently, add "
            "GROQ_API_KEY to .streamlit/secrets.toml.",
        )
        if api_key:
            st.success("Using the key entered in this session.", icon="🔑")
        else:
            st.warning(
                "No key found. Paste a key above (https://console.groq.com/keys) or add "
                "`GROQ_API_KEY = \"gsk_...\"` to `.streamlit/secrets.toml`.",
                icon="⚠️",
            )
    st.header("Settings")
    strategy = st.selectbox(
        "Chunking strategy (index)",
        STRATEGIES,
        index=STRATEGIES.index(CHUNKING_STRATEGY),
        help="semantic_adjusted_v2 scored best on the retrieval evaluation (R@5 96%).",
    )

    try:
        retriever = load_retriever(strategy)
    except Exception as error:  # index missing or built with another model
        st.error(
            f"Cannot open the index: {error}\n\nBuild it with `python scripts/build_index.py all`."
        )
        st.stop()

    top_k = st.slider("Chunks retrieved (top-k)", 1, 10, TOP_K)

    all_sources = retriever.list_sources()
    scope = st.radio("Documents searched", ["All documents", "Selected documents"], horizontal=True)
    selected_sources = None
    if scope == "Selected documents":
        selected_sources = st.multiselect(
            "Documents",
            all_sources,
            default=all_sources[:3],
            format_func=lambda source: source.split("/")[-1],
        )
        if not selected_sources:
            st.info("Select at least one document.")

    show_chunks = st.toggle("Diagnostic mode (show retrieved chunks)", value=False)

    if st.button("New conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        f"Corpus: {len(all_sources)} documents · {retriever.collection.count()} chunks  \n"
        f"Embeddings: `{EMBEDDING_MODEL}`  \n"
        f"LLM: `{LLM_MODEL}` (Groq)"
    )

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []  # {"role": "user"|"assistant", "content": str, "result": RAGAnswer}

if not st.session_state.messages:
    st.markdown("**Try one of these:**")
    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES):
        if column.button(example, use_container_width=True):
            st.session_state.pending = example
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "🛡️"):
        if message["role"] == "user":
            st.markdown(md(message["content"]))
        elif message.get("result") is not None:
            render_answer(message["result"], show_chunks)
        else:
            st.error(message["content"])

question = st.chat_input("Ask a question about the security policies...")
if not question:
    question = st.session_state.pop("pending", None)

if question:
    if selected_sources is not None and not selected_sources:
        st.warning("Select at least one document in the sidebar.")
        st.stop()
    if not api_key:
        st.warning("Add a Groq API key in the sidebar first.", icon="🔑")
        st.stop()

    # Earlier answered turns, for follow-up questions.
    history = [
        (m["result"].question, m["result"].answer)
        for m in st.session_state.messages
        if m["role"] == "assistant" and m.get("result") is not None and not m["result"].insufficient
    ]

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(md(question))

    with st.chat_message("assistant", avatar="🛡️"):
        with st.spinner("Searching the policies and writing the answer..."):
            try:
                result = get_pipeline(strategy, api_key).answer(
                    question, history=history, sources=selected_sources, k=top_k
                )
            except AuthenticationError:
                result = None
                error = (
                    f"The Groq API key ({key_origin}) was rejected. Check it in the sidebar or in "
                    "`.streamlit/secrets.toml`."
                )
            except LLMUnavailableError:
                result = None
                error = "All Groq models are rate-limited right now. Please try again later."
            except Exception as exc:  # network errors, invalid key, ...
                result = None
                error = f"Something went wrong: {exc}"

        if result is not None:
            render_answer(result, show_chunks)
            st.session_state.messages.append(
                {"role": "assistant", "content": result.answer, "result": result}
            )
        else:
            st.error(error)
            st.session_state.messages.append({"role": "assistant", "content": error, "result": None})
