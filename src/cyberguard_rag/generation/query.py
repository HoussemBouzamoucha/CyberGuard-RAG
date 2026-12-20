"""
Query rewriting, before retrieval.

The embedding model is English-only and sees one question at a time, so the
user's question is rewritten by the LLM into a standalone English search query:
- questions in other languages (e.g. French) are translated;
- follow-ups ("and for passwords?") are completed from the conversation.
The answer itself is still generated for the original question.

Standalone English questions are NOT rewritten: on the eval set, rewriting them
lowered R@5 from 96% to 87% (the LLM adds generic words) and broke the
"not enough information" cut-off. needs_rewrite() decides this without an LLM
call, which also saves API requests.
"""

import re

# Function words that are frequent in questions; used to tell English from
# other languages (mainly French) cheaply.
_ENGLISH_WORDS = {
    "the", "a", "an", "is", "are", "was", "be", "do", "does", "did", "what", "how", "who",
    "which", "when", "where", "why", "must", "should", "can", "may", "of", "to", "for",
    "in", "on", "with", "by", "and", "or", "if", "my", "our", "we", "i", "it", "this", "that",
    "there", "have", "has", "need", "long", "many", "much", "any", "allowed",
}
_FRENCH_WORDS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "est", "sont", "que", "qui", "quoi",
    "quel", "quelle", "quels", "quelles", "comment", "combien", "pourquoi", "quand", "où",
    "faut", "doit", "doivent", "peut", "pour", "avec", "dans", "sur", "par", "et", "ou",
    "mon", "ma", "mes", "notre", "nos", "je", "nous", "vous", "il", "elle", "ce", "cette",
    "ces", "pas", "ne", "au", "aux", "en", "y", "a-t-il", "est-ce",
}

REWRITE_PROMPT = """You prepare the user's latest question for a search over cybersecurity policy \
documents written in English.
- If the question is already in English and makes sense on its own, output it EXACTLY as written, \
unchanged.
- If it is in another language, translate it to English faithfully.
- If it refers to earlier messages (e.g. "and for that?", "what about passwords?"), rewrite it so it \
makes sense on its own, using the conversation.
- Never add words that are not implied by the question (such as "company", "policy", "procedure"), \
never answer it, and keep every specific term, number and name.
Output only the resulting question, on one line."""

MAX_HISTORY_TURNS = 3


def looks_english(text: str) -> bool:
    """Heuristic: more English than French function words, no French accents."""
    words = re.findall(r"[a-zà-ÿ'-]+", text.lower())
    if any(ch in text.lower() for ch in "éèêàùçôîâûœ"):
        return False
    english = sum(word in _ENGLISH_WORDS for word in words)
    french = sum(word in _FRENCH_WORDS for word in words)
    return english >= french


def needs_rewrite(question: str, history: list[tuple[str, str]] | None = None) -> bool:
    """Rewrite only follow-ups (a conversation exists) and non-English questions."""
    return bool(history) or not looks_english(question)


def build_rewrite_messages(
    question: str, history: list[tuple[str, str]] | None = None
) -> list[dict[str, str]]:
    conversation = "\n".join(
        f"User: {past_question}\nAssistant: {past_answer}"
        for past_question, past_answer in (history or [])[-MAX_HISTORY_TURNS:]
    )
    content = (
        f"Conversation so far:\n{conversation}\n\n" if conversation else ""
    ) + f"Latest question: {question.strip()}"
    return [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": content},
    ]


def clean_query(text: str, fallback: str) -> str:
    """Keep the first non-empty line, without quotes; fall back if empty."""
    for line in text.splitlines():
        line = line.strip().strip('"').strip("'").strip()
        if line:
            return line
    return fallback
