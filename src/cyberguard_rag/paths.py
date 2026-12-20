"""Central project paths, resolved from this file so scripts work from any cwd."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "raw" / "corpus"          # source policy PDFs, by domain
CHUNKS_DIR = DATA_DIR / "processed" / "chunks"    # chunker outputs (*.jsonl)
INDEX_DIR = DATA_DIR / "index"                    # vector store / embeddings

CONFIG_DIR = PROJECT_ROOT / "config"
EVAL_DIR = PROJECT_ROOT / "eval"
EVAL_DATASETS_DIR = EVAL_DIR / "datasets"         # question/answer test sets
EVAL_RESULTS_DIR = EVAL_DIR / "results"           # evaluation run outputs
