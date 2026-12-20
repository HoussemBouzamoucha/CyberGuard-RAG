# Evaluation datasets

## `retrieval_eval_v1.jsonl`

50 questions with a known answer key, used to **grade** the system. They are
never given to the retriever or the LLM as context.

- **Retrieval eval:** send `question` to the retriever and check whether the
  top-k chunks include an `expected` (source, page). Report Recall@k and MRR
  for each chunking strategy.
- **End-to-end eval (later):** send `question` through the full pipeline and
  compare the generated answer with `reference_answer` for correctness,
  faithfulness and citations.

### Fields

| Field | Meaning |
|---|---|
| `id` | `q001` … `q050` |
| `question` | What a user would ask, paraphrased rather than copied from the source |
| `type` | `single_fact`, `list`, `multi_page`, `multi_doc`, `coverage_toc`, `unanswerable` |
| `answerable` | `false` only for `unanswerable` questions (the topic is not in the corpus) |
| `domains` | Corpus domain folder(s) of the expected sources |
| `expected` | List of `{source, page}` locations holding the answer. `page` is the 1-based **PDF page index**, the same as the chunk `page` field. `coverage_toc` items also carry `chunk_type: "toc"` |
| `evidence` | One verbatim quote per `expected` entry, taken from that page |
| `reference_answer` | A short correct answer supported by the evidence |

### Mix

| Type | Count | Tests |
|---|---|---|
| single_fact | 23 | Basic retrieval of one requirement |
| list | 11 | Answers made of several items that a chunk boundary could split |
| multi_page | 4 | Answers that need two pages of one document |
| multi_doc | 5 | Answers that need two documents (2 of them cross-domain) |
| coverage_toc | 3 | "Does policy X cover Y?", answered by the TOC chunks |
| unanswerable | 4 | Topics absent from the corpus; the system should say so |

All 19 PDFs are covered.

### Scoring notes

- **multi_page / multi_doc:** report whether *all* expected locations were
  retrieved, not just one.
- **unanswerable:** retrieval scores don't apply. In the end-to-end eval the
  system should decline to answer.
- **Overlap:** log retention appears in two questions on purpose: one names
  the policy, the other is half of a cross-domain question.

### How it was built

Questions were drafted from the extracted page text of each PDF and then
reviewed. Every `evidence` quote is checked against its cited page by
`tests/test_eval_dataset.py`, so if the corpus or the PDF extraction changes,
the test fails instead of the answer key silently going stale. If you edit or
add questions, run `pytest` to re-check them.
