# CyberGuard RAG

Retrieval-augmented question answering over a corpus of cybersecurity policy documents
(access control, incident response, network security, …).

**Live demo:** <https://cyberguard-rag01.streamlit.app/>

## Pipeline

| Stage | Package | Status |
|---|---|---|
| 1. Ingestion & chunking | `cyberguard_rag.ingestion` | done (5 strategies) |
| 2. Embedding & indexing | `cyberguard_rag.indexing` | done (Chroma, one collection per strategy) |
| 3. Retrieval | `cyberguard_rag.retrieval` | done (top-k, metadata filters) |
| 4. Answer generation | `cyberguard_rag.generation` | done (Groq LLM, cited sources with quotes) |
| 5. Evaluation | `cyberguard_rag.evaluation` | retrieval done; answer quality todo |

## Layout

```
CyberGuard RAG/
├── config/                     settings template (.env lives at root, untracked)
├── data/
│   ├── raw/corpus/<Domain>/    source policy PDFs (folder name = domain metadata)
│   ├── processed/chunks/       chunker outputs, one JSONL per strategy
│   └── index/                  vector store (generated)
├── eval/
│   ├── datasets/               test questions + expected sources/answers
│   └── results/                evaluation run outputs (generated)
├── notebooks/                  exploration
├── scripts/                    command-line entry points
├── src/cyberguard_rag/
│   ├── paths.py                all project paths, in one place
│   ├── ingestion/chunkers/     fixed_size, structure_aware, semantic,
│   │                           semantic_adjusted, semantic_adjusted_v2
│   ├── indexing/
│   ├── retrieval/
│   ├── generation/
│   └── evaluation/
└── tests/
```

## Corpus sources

The corpus is 19 public cybersecurity policy templates (156 pages, English,
extractable text, no OCR needed) downloaded from
[incidentresponse.com/documents](https://www.incidentresponse.com/documents/).
They are used here for educational purposes only. Every PDF is committed in
`data/raw/corpus/`; the folder name gives the `domain` metadata of its chunks.

| Domain | Document | Pages | File | Source |
|---|---|---|---|---|
| Access Management | Access Control Policy | 6 | [`access-control-policy.pdf`](data/raw/corpus/Access_Management/access-control-policy.pdf) | <https://www.incidentresponse.com/documents/access-control-policy/> |
| Access Management | Account Management Policy | 5 | [`account-management-policy.pdf`](data/raw/corpus/Access_Management/account-management-policy.pdf) | <https://www.incidentresponse.com/documents/account-management-policy/> |
| Access Management | Password Management Policy | 5 | [`password-management-policy.pdf`](data/raw/corpus/Access_Management/password-management-policy.pdf) | <https://www.incidentresponse.com/documents/password-management-policy/> |
| Business Continuity | Backup and Recovery Policy | 4 | [`backup-and-recovery-policy.pdf`](data/raw/corpus/Business_Continuity/backup-and-recovery-policy.pdf) | <https://www.incidentresponse.com/documents/backup-and-recovery-policy/> |
| Business Continuity | Business Continuity Policy | 4 | [`business-continuity-policy.pdf`](data/raw/corpus/Business_Continuity/business-continuity-policy.pdf) | <https://www.incidentresponse.com/documents/business-continuity-policy/> |
| Data Protection | Data Classification Policy | 5 | [`data-classification-policy.pdf`](data/raw/corpus/Data_Protection/data-classification-policy.pdf) | <https://www.incidentresponse.com/documents/data-classification-policy/> |
| Data Protection | Encryption Policy | 4 | [`encryption-policy.pdf`](data/raw/corpus/Data_Protection/encryption-policy.pdf) | <https://www.incidentresponse.com/documents/encryption-policy/> |
| Endpoint Security | Malicious Software Management Policy | 4 | [`malicious-software-management-policy.pdf`](data/raw/corpus/Endpoint_Security/malicious-software-management-policy.pdf) | <https://www.incidentresponse.com/documents/malicious-software-management-policy/> |
| Endpoint Security | Personal Computer Security Policy | 6 | [`personal-computer-security-policy.pdf`](data/raw/corpus/Endpoint_Security/personal-computer-security-policy.pdf) | <https://www.incidentresponse.com/documents/personal-computer-security-policy/> |
| Governance | IT Risk Management Policy | 7 | [`it-risk-management-policy.pdf`](data/raw/corpus/Governance/it-risk-management-policy.pdf) | <https://www.incidentresponse.com/documents/it-risk-management-policy/> |
| Governance | Third Party Security Management Policy | 6 | [`third-party-security-management-policy.pdf`](data/raw/corpus/Governance/third-party-security-management-policy.pdf) | <https://www.incidentresponse.com/documents/third-party-security-management-policy/> |
| Incident Response | Incident Reporting and Response Policy | 11 | [`incident-reporting-and-response-policy.pdf`](data/raw/corpus/Incident_Response/incident-reporting-and-response-policy.pdf) | <https://www.incidentresponse.com/documents/incident-reporting-and-response-policy/> |
| Incident Response | Incident Response Plan | 4 | [`incident-response-plan.pdf`](data/raw/corpus/Incident_Response/incident-response-plan.pdf) | <https://www.incidentresponse.com/documents/incident-response-plan/> |
| Incident Response | Security Incident Response Procedures | 56 | [`security-incident-response-procedures.pdf`](data/raw/corpus/Incident_Response/security-incident-response-procedures.pdf) | <https://www.incidentresponse.com/documents/security-incident-response-procedures/> |
| Network Security | Firewall Policy | 4 | [`firewall-policy.pdf`](data/raw/corpus/Network_Security/firewall-policy.pdf) | <https://www.incidentresponse.com/documents/firewall-policy/> |
| Network Security | Network Security Management Policy | 8 | [`network-security-management-policy.pdf`](data/raw/corpus/Network_Security/network-security-management-policy.pdf) | <https://www.incidentresponse.com/documents/network-security-management-policy/> |
| Network Security | Wireless Security Policy | 7 | [`wireless-security-policy.pdf`](data/raw/corpus/Network_Security/wireless-security-policy.pdf) | <https://www.incidentresponse.com/documents/wireless-security-policy/> |
| Operations | Log Management and Monitoring Policy | 5 | [`log-management-and-monitoring-policy.pdf`](data/raw/corpus/Operations/log-management-and-monitoring-policy.pdf) | <https://www.incidentresponse.com/documents/log-management-and-monitoring-policy/> |
| Operations | Patch Management Policy | 5 | [`patch-management-policy.pdf`](data/raw/corpus/Operations/patch-management-policy.pdf) | <https://www.incidentresponse.com/documents/patch-management-policy/> |

## Quick start

```
python -m venv .venv
.venv\Scripts\activate                 # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_index.py all      # embed the chunks into Chroma (~2 min, once)
streamlit run app.py                   # web interface at http://localhost:8501
python scripts/ask.py                  # or: ask questions in the terminal
```

The chunk files are included in the repository, so chunking does not need to
be re-run. The vector index is generated locally by `build_index.py`.

### Groq API key

Get a free key at https://console.groq.com/keys. Each interface reads it from:

| Interface | Where to put the key |
|---|---|
| Web app (`app.py`) | `.streamlit/secrets.toml`: `GROQ_API_KEY = "gsk_..."` (template: `config/secrets.example.toml`). Without it, the sidebar asks for a key, kept only for the browser session |
| Terminal (`ask.py`) and scripts | `.env`: `GROQ_API_KEY=gsk_...` (template: `config/settings.example.env`) |

The web app also falls back to `.env` when no Streamlit secret is set. Both
files are git-ignored. Never commit a real key.

## Web interface

```
streamlit run app.py
```

- Type a question in the chat box, or click one of the example questions.
- Each answer shows its cited sources: document, page and a verbatim
  supporting sentence. When the documents do not cover the question, a
  "not enough information" warning is shown instead of an answer.
- The conversation is kept for the session, so follow-up questions work.
  **New conversation** in the sidebar clears it.
- Sidebar settings:
  - **Chunking strategy:** which index to query.
  - **Top-k:** how many chunks are retrieved.
  - **Documents searched:** the whole corpus, or only selected documents.
  - **Diagnostic mode:** shows the retrieved chunks with their similarity
    scores under each answer.

## Ask questions in the terminal

```
python scripts/ask.py                       # interactive session
python scripts/ask.py "Who approves remote access for contractors?"   # one question
```

In the interactive session, `/chunks` toggles a diagnostic view of the
retrieved chunks and their similarity scores, `/reset` starts a new
conversation and `/exit` quits. The session keeps its history, so follow-up
questions work ("and for passwords?").

How a question is answered (`src/cyberguard_rag/pipeline.py`):

1. Non-English questions and follow-ups are rewritten by the LLM into a
   standalone English search query (the embedding model is English-only).
   Standalone English questions are used as they are.
2. The query is embedded with the same model as the chunks, and the top 5
   chunks are retrieved from the `semantic_adjusted_v2` collection.
3. If the best chunk's similarity is below 0.45, the app replies that the
   documents do not contain the information, without calling the LLM.
4. Otherwise the LLM (Groq, `openai/gpt-oss-120b`) answers from the numbered
   chunks only, citing them as [n], or replies that the information is missing.
5. Each cited source is shown with its document, page and a verbatim
   supporting sentence picked from the chunk.

Groq's free tier allows about 100 requests per day per model. When the main
model is rate-limited, `openai/gpt-oss-20b` and then `qwen/qwen3.8-27b` are used.

## Run chunking

```
python scripts/run_chunking.py semantic_adjusted_v2   # one strategy
python scripts/run_chunking.py all                    # every strategy
```

| Strategy | Output file |
|---|---|
| `fixed_size` | `chunks.jsonl` |
| `structure_aware` | `chunks_structure_aware.jsonl` |
| `semantic` | `chunk_semantic.jsonl` |
| `semantic_adjusted` | `chunk_semantic_adjusted.jsonl` |
| `semantic_adjusted_v2` | `chunk_semantic_adjusted_2.jsonl` |

Every record has a `chunk_type`:

- `text`: regular page content.
- `toc`: the document's table of contents, rendered as a Markdown table
  (`Section | Page`, plus `No.` for numbered TOCs). It is produced by
  `cyberguard_rag/ingestion/toc.py`, which removes the dot-leader TOC lines
  from the page text. Large TOCs are split into parts that repeat the header.
  The page numbers are the ones printed in the TOC, not the PDF page index.

## Build the vector index

```
python scripts/build_index.py all                     # every strategy
python scripts/build_index.py semantic_adjusted_v2    # one strategy
python scripts/build_index.py all --fresh             # wipe and rebuild (after a model change)
```

Chunks are embedded with `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`,
384 dimensions, normalised). It reads at most 256 tokens per chunk, so the end of
4-22% of chunks (depending on strategy) is not embedded, though the full text is
still stored. `BAAI/bge-small-en-v1.5` (512 tokens) was tested as a replacement
and scored lower on the eval set (average R@3 77% vs 86%), so MiniLM stays the
default. Models that expect a question prefix, like bge, get one automatically and stored in Chroma at `data/index/chroma/`, one
collection per chunking strategy, using cosine distance. Every chunk field
except `text` is stored as metadata, so results can be filtered at query time
(e.g. by `source`, `domain` or `chunk_type`). Rebuilding replaces a
collection. The model name is saved on each collection, and opening it with
a different model is refused. The index is generated, so it is not committed.

## Retrieval

```python
from cyberguard_rag.retrieval.retriever import Retriever

retriever = Retriever()                       # CHUNKING_STRATEGY, EMBEDDING_MODEL
for hit in retriever.retrieve("How long must logs be kept?", k=5):
    print(hit.score, hit.source, hit.page, hit.text[:80])
```

Options: `sources=[...]` searches only those documents (e.g. a 5-document
subset of the corpus), and `include_toc=False` leaves out table-of-contents
chunks. `score` is cosine similarity (1.0 = same meaning).

## Evaluate retrieval

```
python scripts/evaluate_retrieval.py all
```

Runs the 50 questions in `eval/datasets/retrieval_eval_v1.jsonl` against every
strategy and writes `summary.md`, `summary.json` and `per_question.jsonl` to
`eval/results/retrieval_<timestamp>/`. A hit means the retrieved chunk contains
the expected evidence quote; multi-location questions need every quote.

Results with `all-MiniLM-L6-v2` (46 answerable questions):

| Strategy | R@1 | R@3 | R@5 | MRR |
|---|---|---|---|---|
| fixed_size | 52% | 89% | 91% | 0.708 |
| structure_aware | 61% | 85% | 93% | 0.729 |
| semantic | 65% | 87% | 87% | 0.755 |
| semantic_adjusted | 72% | 83% | 87% | 0.782 |
| **semantic_adjusted_v2** | 63% | 85% | **96%** | 0.749 |

The app uses `semantic_adjusted_v2` with k=5. The LLM reads all five
retrieved chunks, so R@5 matters most, and v2 has the best R@5 (96%). It is
also the only strategy whose weakest answerable question (top-1 similarity
0.48) scores above every unanswerable one (0.43 at most).

## HTTP service (Docker)

`api.py` serves the pipeline over HTTP. The
[Agentic-CyberGuard](https://github.com/HoussemBouzamoucha/Agentic-CyberGuard)
project uses it to search the policies.

```
docker build -t cyberguard-rag .
docker run -p 127.0.0.1:8000:8000 cyberguard-rag
```

The first build downloads PyTorch and the embedding model. The service then
needs about a minute to start.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and number of indexed chunks |
| `GET /sources` | Documents of the corpus |
| `POST /retrieve` | Best chunks for `{"query": "...", "k": 5}`; no API key needed |
| `POST /answer` | Full RAG answer for `{"question": "..."}`; needs a Groq key: add `-e GROQ_API_KEY=gsk_...` to `docker run` |

There is no authentication, so keep the service on the local computer.

## Tests

```
pip install -e .[dev]
pytest
```
