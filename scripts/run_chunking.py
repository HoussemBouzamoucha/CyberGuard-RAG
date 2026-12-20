"""Run one or all chunking strategies.

Usage (from anywhere):
    python scripts/run_chunking.py semantic_adjusted_v2
    python scripts/run_chunking.py all
"""

import argparse
import runpy
import sys  
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from cyberguard_rag.strategies import STRATEGIES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("strategy", choices=STRATEGIES + ["all"])
    args = parser.parse_args()

    selected = STRATEGIES if args.strategy == "all" else [args.strategy]
    for name in selected:
        print(f"\n##### {name} #####")
        # Modules are imported lazily: the semantic ones load models at import.
        runpy.run_module(
            f"cyberguard_rag.ingestion.chunkers.{name}", run_name="__main__"
        )


if __name__ == "__main__":
    main()
