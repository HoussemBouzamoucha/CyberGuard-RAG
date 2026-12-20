"""Ask the CyberGuard RAG assistant questions from the terminal.

Usage (from anywhere):
    python scripts/ask.py                      # interactive: prompts for questions
    python scripts/ask.py "How long must audit logs be kept?"   # one question
    python scripts/ask.py --show-chunks        # also print the retrieved chunks

Interactive commands:
    /chunks   toggle showing the retrieved chunks (diagnostic mode)
    /reset    forget the conversation history
    /exit     quit (or an empty line, Ctrl+C, Ctrl+Z / Ctrl+D)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyberguard_rag.generation.llm import LLMUnavailableError  # noqa: E402
from cyberguard_rag.pipeline import RAGAnswer, RAGPipeline  # noqa: E402


def print_result(result: RAGAnswer, show_chunks: bool) -> None:
    if result.search_query != result.question:
        print(f"(searched for: {result.search_query})\n")
    print(result.answer)
    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"  [{source.number}] {source.source}, page {source.page}")
            if source.quote:
                print(f'      "{source.quote}"')
    print(
        f"\n({result.reason}; retrieval {result.retrieval_seconds:.2f}s, "
        f"generation {result.generation_seconds:.2f}s"
        + (f"; model {result.model}" if result.model else "")
        + ")"
    )

    if show_chunks:
        print("\nRetrieved chunks:")
        for number, chunk in enumerate(result.chunks, 1):
            print(
                f"\n[{number}] score {chunk.score:.3f}  {chunk.source}, "
                f"page {chunk.page} ({chunk.chunk_type})"
            )
            preview = chunk.text[:300].replace("\n", " ")
            print("    " + preview + ("..." if len(chunk.text) > 300 else ""))


def ask(pipeline: RAGPipeline, question: str, history, show_chunks: bool) -> RAGAnswer | None:
    try:
        result = pipeline.answer(question, history=history)
    except LLMUnavailableError as error:
        print(f"\n{error}")
        return None
    print_result(result, show_chunks)
    return result


def interactive(pipeline: RAGPipeline, show_chunks: bool) -> None:
    print("CyberGuard - ask about the cybersecurity policies.")
    print("Commands: /chunks (show retrieved chunks), /reset (new conversation), /exit\n")
    history: list[tuple[str, str]] = []

    while True:
        try:
            question = input("Question> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question or question.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if question.lower() == "/chunks":
            show_chunks = not show_chunks
            print(f"Showing retrieved chunks: {'on' if show_chunks else 'off'}\n")
            continue
        if question.lower() == "/reset":
            history.clear()
            print("Conversation history cleared.\n")
            continue

        print()
        try:
            result = ask(pipeline, question, history, show_chunks)
        except KeyboardInterrupt:
            print("\n(cancelled)\n")
            continue
        # Keep answered turns so follow-up questions have context.
        if result is not None and not result.insufficient:
            history.append((question, result.answer))
        print("\n" + "-" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--show-chunks", action="store_true", help="print retrieved chunks")
    args = parser.parse_args()

    # Windows consoles default to a legacy code page; LLM output may contain
    # characters it cannot encode.
    for stream in (sys.stdout, sys.stdin):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    print("Loading models...", end="", flush=True)
    pipeline = RAGPipeline()
    print(" ready.\n")

    if args.question:
        ask(pipeline, args.question, history=None, show_chunks=args.show_chunks)
    else:
        interactive(pipeline, args.show_chunks)


if __name__ == "__main__":
    main()
