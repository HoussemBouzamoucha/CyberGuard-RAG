"""
Streamlit interface, run headless. Uses the real index and embedding model;
the question asked is off-topic, so it is rejected by the relevance cut-off
before any LLM call (no Groq request is spent).
"""

import pytest
from streamlit.testing.v1 import AppTest

from cyberguard_rag.indexing.store import open_client
from cyberguard_rag.paths import PROJECT_ROOT
from cyberguard_rag.settings import CHROMA_DIR, CHUNKING_STRATEGY, GROQ_API_KEY

built = CHROMA_DIR.exists() and CHUNKING_STRATEGY in {
    c.name for c in open_client(CHROMA_DIR).list_collections()
}
pytestmark = pytest.mark.skipif(
    not (built and GROQ_API_KEY), reason="needs the built index and a GROQ_API_KEY"
)


@pytest.fixture
def app():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception, at.exception
    return at


def test_page_loads_with_defaults(app):
    assert "CyberGuard" in app.title[0].value
    assert app.sidebar.selectbox[0].value == CHUNKING_STRATEGY
    assert "19 documents" in app.sidebar.caption[0].value


def test_off_topic_question_is_flagged_with_diagnostics(app):
    app.sidebar.toggle[0].set_value(True).run()
    app.chat_input[0].set_value("Will the company pay the ransom if we are hit by ransomware?").run()

    assert not app.exception, app.exception
    assert any("do not contain enough information" in w.value for w in app.warning)
    assert any(e.label.startswith("Diagnostic: 5 retrieved chunks") for e in app.expander)
    assert [m["role"] for m in app.session_state.messages] == ["user", "assistant"]


def test_document_filter(app):
    app.sidebar.radio[0].set_value("Selected documents").run()
    assert len(app.sidebar.multiselect[0].value) == 3
