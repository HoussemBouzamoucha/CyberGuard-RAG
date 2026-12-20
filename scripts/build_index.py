"""Embed chunk files and (re)build the Chroma index, one collection per strategy.

Usage (from anywhere):
    python scripts/build_index.py all
    python scripts/build_index.py semantic_adjusted_v2
    python scripts/build_index.py all --fresh   # wipe the index folder first

Chroma keeps the files of replaced collections on disk, so use --fresh after
changing the embedding model to start from an empty index.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyberguard_rag.indexing.embedder import get_embedder  # noqa: E402
from cyberguard_rag.indexing.store import build_strategy_index, open_client  # noqa: E402
from cyberguard_rag.settings import CHROMA_DIR, EMBEDDING_MODEL  # noqa: E402
from cyberguard_rag.strategies import STRATEGIES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("strategy", choices=STRATEGIES + ["all"])
    parser.add_argument("--model", default=EMBEDDING_MODEL, help="embedding model")
    parser.add_argument(
        "--fresh", action="store_true", help="delete the whole index folder before building"
    )
    args = parser.parse_args()

    if args.fresh and args.strategy != "all":
        parser.error("--fresh deletes every collection; use it with 'all'")

    started = time.perf_counter()
    embedder = get_embedder(args.model)
    print(f"Embedding model: {args.model} ({embedder.dimension} dimensions)")
    print(f"Index location:  {CHROMA_DIR}")

    if args.fresh and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
        print("Deleted the existing index (--fresh)")

    client = open_client(CHROMA_DIR)
    selected = STRATEGIES if args.strategy == "all" else [args.strategy]
    for strategy in selected:
        t0 = time.perf_counter()
        collection = build_strategy_index(client, strategy, embedder)
        print(f"  {strategy:22s} {collection.count():4d} chunks  {time.perf_counter() - t0:5.1f}s")

    print(f"Done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
