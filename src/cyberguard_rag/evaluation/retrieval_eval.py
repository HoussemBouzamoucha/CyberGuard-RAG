"""
Retrieval evaluation against eval/datasets/retrieval_eval_v1.jsonl.

A retrieved chunk is a hit for an expected location when it contains that
location's evidence quote (compared on letters and digits only, so chunker
reformatting such as "( B)" or dropped bullet characters does not matter).
Questions with several evidence quotes (multi_page, multi_doc) count as found
at rank r only when *all* quotes appear within the top r.

Metrics, for answerable questions:
    R@k     share of questions whose evidence is all within the top k
    MRR     mean of 1/rank (rank at which all evidence is found; 0 beyond k_max)
    Page R@5  looser check: the expected source+page appears in the top 5
For unanswerable questions, the top-1 similarity is reported for reference.
"""

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cyberguard_rag.retrieval.retriever import RetrievedChunk, Retriever

K_VALUES = (1, 3, 5)


def load_eval_set(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


def first_rank(retrieved: list[RetrievedChunk], match) -> int | None:
    """1-based rank of the first chunk satisfying `match`, or None."""
    return next((rank for rank, chunk in enumerate(retrieved, 1) if match(chunk)), None)


@dataclass
class QuestionResult:
    id: str
    type: str
    answerable: bool
    evidence_ranks: list[int | None]  # per expected location, answer-in-chunk
    page_ranks: list[int | None]      # per expected location, source+page match
    top1_score: float | None
    retrieved: list[dict[str, Any]]   # id, source, page, chunk_type, score

    @staticmethod
    def _all_found(ranks: list[int | None]) -> int | None:
        if not ranks or any(rank is None for rank in ranks):
            return None
        return max(ranks)

    @property
    def rank(self) -> int | None:
        """Rank at which every evidence quote has been retrieved."""
        return self._all_found(self.evidence_ranks)

    @property
    def page_rank(self) -> int | None:
        return self._all_found(self.page_ranks)


def score_question(item: dict[str, Any], retrieved: list[RetrievedChunk]) -> QuestionResult:
    normalized = [normalize(chunk.text) for chunk in retrieved]
    evidence_ranks, page_ranks = [], []

    for expected, evidence in zip(item["expected"], item["evidence"]):
        quote = normalize(evidence)
        evidence_ranks.append(
            next((rank for rank, text in enumerate(normalized, 1) if quote in text), None)
        )
        page_ranks.append(
            first_rank(
                retrieved,
                lambda chunk: chunk.source == expected["source"]
                and chunk.page == expected["page"],
            )
        )

    return QuestionResult(
        id=item["id"],
        type=item["type"],
        answerable=item["answerable"],
        evidence_ranks=evidence_ranks,
        page_ranks=page_ranks,
        top1_score=retrieved[0].score if retrieved else None,
        retrieved=[
            {
                "id": chunk.id,
                "source": chunk.source,
                "page": chunk.page,
                "chunk_type": chunk.chunk_type,
                "score": round(chunk.score, 4),
            }
            for chunk in retrieved
        ],
    )


def summarize(results: list[QuestionResult]) -> dict[str, Any]:
    answerable = [result for result in results if result.answerable]
    unanswerable = [result for result in results if not result.answerable]
    n = len(answerable)

    def recall(rank_of, k: int, subset=answerable) -> float:
        return sum(1 for r in subset if (rank := rank_of(r)) is not None and rank <= k) / len(subset)

    summary: dict[str, Any] = {
        "answerable_questions": n,
        **{f"R@{k}": recall(lambda r: r.rank, k) for k in K_VALUES},
        "MRR": sum(1 / r.rank for r in answerable if r.rank) / n,
        "page_R@5": recall(lambda r: r.page_rank, 5),
    }

    by_type: dict[str, list[QuestionResult]] = defaultdict(list)
    for result in answerable:
        by_type[result.type].append(result)
    summary["R@3_by_type"] = {
        name: recall(lambda r: r.rank, 3, group) for name, group in sorted(by_type.items())
    }

    scores_answerable = [r.top1_score for r in answerable if r.top1_score is not None]
    scores_unanswerable = [r.top1_score for r in unanswerable if r.top1_score is not None]
    summary["top1_score"] = {
        "answerable_min": min(scores_answerable, default=None),
        "answerable_median": sorted(scores_answerable)[len(scores_answerable) // 2]
        if scores_answerable
        else None,
        "unanswerable_max": max(scores_unanswerable, default=None),
    }
    return summary


def evaluate_strategy(
    retriever: Retriever, items: list[dict[str, Any]], k_max: int = 10
) -> tuple[dict[str, Any], list[QuestionResult]]:
    results = [
        score_question(item, retriever.retrieve(item["question"], k=k_max)) for item in items
    ]
    return summarize(results), results


def render_markdown(
    summaries: dict[str, dict[str, Any]], embedding_model: str, dataset: str, k_max: int
) -> str:
    lines = [
        "# Retrieval evaluation",
        "",
        f"- Dataset: `{dataset}`",
        f"- Embedding model: `{embedding_model}`",
        f"- Retrieved per question: top {k_max}",
        "- Hit = the retrieved chunk contains the expected evidence quote; "
        "multi-location questions need all quotes.",
        "",
        "| Strategy | R@1 | R@3 | R@5 | MRR | Page R@5 |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {s['R@1']:.0%} | {s['R@3']:.0%} | {s['R@5']:.0%} "
            f"| {s['MRR']:.3f} | {s['page_R@5']:.0%} |"
        )

    types = sorted({t for s in summaries.values() for t in s["R@3_by_type"]})
    lines += ["", "## R@3 by question type", "", "| Strategy | " + " | ".join(types) + " |",
              "|---|" + "---|" * len(types)]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | " + " | ".join(f"{s['R@3_by_type'].get(t, 0):.0%}" for t in types) + " |"
        )

    lines += ["", "## Top-1 similarity (answerable vs unanswerable)", "",
              "| Strategy | Answerable min | Answerable median | Unanswerable max |", "|---|---|---|---|"]
    for name, s in summaries.items():
        t = s["top1_score"]
        lines.append(
            f"| {name} | {t['answerable_min']:.2f} | {t['answerable_median']:.2f} "
            f"| {t['unanswerable_max']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def write_results(
    out_dir: Path,
    summaries: dict[str, dict[str, Any]],
    per_question: dict[str, list[QuestionResult]],
    markdown: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (out_dir / "per_question.jsonl").open("w", encoding="utf-8") as f:
        for strategy, results in per_question.items():
            for result in results:
                record = {"strategy": strategy, **asdict(result), "rank": result.rank}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
