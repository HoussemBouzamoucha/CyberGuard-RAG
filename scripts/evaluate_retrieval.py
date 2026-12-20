"""Run the retrieval evaluation over one or all chunking strategies.

Usage (from anywhere):
    python scripts/evaluate_retrieval.py all
    python scripts/evaluate_retrieval.py semantic_adjusted_v2 --k-max 10

Writes summary.md, summary.json and per_question.jsonl to
eval/results/retrieval_<timestamp>/ and prints the summary table.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cyberguard_rag.evaluation.retrieval_eval import (  # noqa: E402
    evaluate_strategy,
    load_eval_set,
    render_markdown,
    write_results,
)
from cyberguard_rag.paths import EVAL_DATASETS_DIR, EVAL_RESULTS_DIR  # noqa: E402
from cyberguard_rag.retrieval.retriever import Retriever  # noqa: E402
from cyberguard_rag.settings import EMBEDDING_MODEL  # noqa: E402
from cyberguard_rag.strategies import STRATEGIES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("strategy", choices=STRATEGIES + ["all"])
    parser.add_argument("--dataset", type=Path, default=EVAL_DATASETS_DIR / "retrieval_eval_v1.jsonl")
    parser.add_argument("--k-max", type=int, default=10, help="chunks retrieved per question")
    args = parser.parse_args()

    items = load_eval_set(args.dataset)
    selected = STRATEGIES if args.strategy == "all" else [args.strategy]

    summaries, per_question = {}, {}
    for strategy in selected:
        retriever = Retriever(strategy=strategy, embedding_model=EMBEDDING_MODEL)
        summaries[strategy], per_question[strategy] = evaluate_strategy(retriever, items, args.k_max)

    markdown = render_markdown(summaries, EMBEDDING_MODEL, args.dataset.name, args.k_max)
    out_dir = EVAL_RESULTS_DIR / f"retrieval_{datetime.now():%Y%m%d-%H%M%S}"
    write_results(out_dir, summaries, per_question, markdown)

    print(markdown)
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
