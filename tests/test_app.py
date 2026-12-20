"""
Streamlit interface, run headless. Uses the real index and embedding model.
No Groq request is made: the only question asked is off-topic, so it is
rejected by the relevance cut-off before any LLM call.
"""

import pytest
from streamlit.testing.v1 import AppTest

from cyberguard_rag import settings
from cyberguard_rag.indexing.store import open_client
from cyberguard_rag.paths import PROJECT_ROOT
from cyberguard_rag.settings import CHROMA_DIR, CHUNKING_STRATEGY

built = CHROMA_DIR.exists() and CHUNKING_STRATEGY in {
    c.name for c in open_client(CHROMA_DIR).list_collections()
}
pytestmark = pytest.mark.skipif(not built, reason="index not built (scripts/build_index.py all)")

OFF_TOPIC = "Will the company pay the ransom if we are hit by ransomware?"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    # Ignore the developer's real keys: .env (already loaded into settings) and
    # .streamlit/secrets.toml (looked up in the working directory).
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)
    monkeypatch.chdir(tmp_path)


def make_app(monkeypatch, secrets_key: str | None) -> AppTest:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=180)
    if secrets_key:
        at.secrets["GROQ_API_KEY"] = secrets_key
    at.run()
    assert not at.exception, at.exception
    return at


def test_key_read_from_streamlit_secrets(monkeypatch):
    at = make_app(monkeypatch, "gsk_test_from_secrets")
    assert any("Streamlit secrets" in s.value for s in at.sidebar.success)
    assert "CyberGuard" in at.title[0].value
    assert at.sidebar.selectbox[0].value == CHUNKING_STRATEGY
    assert "19 documents" in at.sidebar.caption[0].value


def test_without_key_sidebar_asks_for_one(monkeypatch):
    at = make_app(monkeypatch, None)
    assert at.sidebar.text_input(key="typed_api_key").value == ""
    assert any("No key found" in w.value for w in at.sidebar.warning)

    at.chat_input[0].set_value(OFF_TOPIC).run()
    assert any("Add a Groq API key" in w.value for w in at.warning)
    assert not at.session_state.messages  # nothing was asked

    at.sidebar.text_input(key="typed_api_key").input("gsk_typed_in_sidebar").run()
    assert any("entered in this session" in s.value for s in at.sidebar.success)


def test_off_topic_question_is_flagged_with_diagnostics(monkeypatch):
    at = make_app(monkeypatch, "gsk_test_from_secrets")
    at.sidebar.toggle[0].set_value(True).run()
    at.chat_input[0].set_value(OFF_TOPIC).run()

    assert not at.exception, at.exception
    assert any("do not contain enough information" in w.value for w in at.warning)
    assert any(e.label.startswith("Diagnostic: 5 retrieved chunks") for e in at.expander)
    assert [m["role"] for m in at.session_state.messages] == ["user", "assistant"]


def test_document_filter(monkeypatch):
    at = make_app(monkeypatch, "gsk_test_from_secrets")
    at.sidebar.radio[0].set_value("Selected documents").run()
    assert len(at.sidebar.multiselect[0].value) == 3
