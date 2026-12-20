"""
Stage 7: context augmentation.

Builds the chat messages sent to the LLM: rules (system), recent conversation
turns, then the retrieved chunks as numbered sources plus the question.
"""

import re

from cyberguard_rag.retrieval.retriever import RetrievedChunk

# The model starts its reply with this marker when the sources do not contain
# the answer; the pipeline detects it and shows a clear message instead.
NOT_FOUND_MARKER = "[NOT_FOUND]"

SYSTEM_PROMPT = f"""You are CyberGuard, an assistant that answers questions about a company's \
cybersecurity policies.

Rules:
1. Answer ONLY from the numbered sources provided with the question. Do not use outside \
knowledge, and do not guess.
2. Cite the sources you use with their numbers in plain square brackets, e.g. [1] or [2][4], \
right after the statement they support. Use only this citation format.
3. If the sources do not contain the information needed to answer, reply with \
{NOT_FOUND_MARKER} followed by one sentence saying what is missing. Do not answer partially \
from general knowledge.
4. Be concise and precise: quote exact values (durations, numbers, roles) from the sources. \
Use a short list when the answer has several items.
5. Answer in the language of the question."""

MAX_HISTORY_TURNS = 3


def format_sources(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for number, chunk in enumerate(chunks, 1):
        label = f"[{number}] {chunk.source}, page {chunk.page}"
        if chunk.chunk_type == "toc":
            label += " (table of contents)"
        blocks.append(f"{label}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[tuple[str, str]] | None = None,
) -> list[dict[str, str]]:
    """
    history: previous (question, answer) pairs of this session, oldest first.
    Only the last few are included, without their sources, for follow-ups.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for past_question, past_answer in (history or [])[-MAX_HISTORY_TURNS:]:
        messages.append({"role": "user", "content": past_question})
        messages.append({"role": "assistant", "content": past_answer})
    messages.append(
        {
            "role": "user",
            "content": f"Sources:\n\n{format_sources(chunks)}\n\nQuestion: {question.strip()}",
        }
    )
    return messages


# Some models (e.g. gpt-oss) emit their own citation style, like 【2†L1-L4】 or 【1】.
_ALT_CITATION = re.compile(r"【(\d+)(?:†[^】]*)?】")


def normalize_citations(answer: str) -> str:
    """Rewrite alternative citation styles to the [n] format."""
    return _ALT_CITATION.sub(lambda match: f"[{match.group(1)}]", answer)


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    """Source numbers cited as [n] in the answer, in order of first use."""
    seen: list[int] = []
    for match in re.finditer(r"\[(\d+)\]", answer):
        number = int(match.group(1))
        if 1 <= number <= n_sources and number not in seen:
            seen.append(number)
    return seen
