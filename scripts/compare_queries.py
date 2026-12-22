"""Compare original and focused search queries on the same hybrid index."""

import re
from collections.abc import Sequence

from app.rag.fusion import DEFAULT_RRF_K
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.qa import LIBRARY_SOURCE
from app.rag.store import MODEL_ID
from scripts.benchmark_retrieval import (
    CASES,
    Case,
    run_cli,
    summarize_ranks,
    validated_targets,
)
from scripts.tune_retrieval import summarize_candidates, target_ranks


def focus_query(question: str) -> str:
    """Experimental English heuristic for a personal aside followed by a question."""
    match = re.fullmatch(
        r"I [^.!?]+\.\s+((?:who|what|when|where|why|how)\s+[^.!?]+\?)",
        question.strip(),
        re.IGNORECASE,
    )
    if not match:
        return question
    focus = match[1]
    if re.search(
        r"\b(it|its|they|them|their|this|that|these|those|there|one)\b",
        focus,
        re.IGNORECASE,
    ):
        return question
    return focus


async def measure(retriever: HybridRetriever, cases: Sequence[Case] = CASES) -> dict:
    chunks = retriever.index.documents
    targets = validated_targets(chunks, cases)
    rows = []
    for depth in (2, DEFAULT_CANDIDATES):
        for case, target in zip(cases, targets, strict=True):
            focused = focus_query(case.query)
            row = {"depth": depth, "question": case.query, "focused": focused}
            for name, query in (("original", case.query), ("rewrite", focused)):
                hits = await retriever.search(
                    query, candidates=depth, k=DEFAULT_RRF_K, limit=len(chunks)
                )
                rank, worst = target_ranks(hits, target)
                row[name] = {"rank": rank, "worst": worst}
            rows.append(row)
    return {
        "source": LIBRARY_SOURCE,
        "model": MODEL_ID,
        "chunks": len(chunks),
        "rrf_k": DEFAULT_RRF_K,
        "rows": rows,
    }


def report(data: dict) -> None:
    print(f"{data['source']} | {data['chunks']} chunks | k={data['rrf_k']}")
    for depth in sorted({row["depth"] for row in data["rows"]}):
        rows = [row for row in data["rows"] if row["depth"] == depth]
        print(f"\nDepth {depth} per method | {len(rows)} questions")
        print("Query       Recall   Hit@1   Hit@3   Safe@3      MRR")
        for name in ("original", "rewrite"):
            stats = summarize_candidates([r[name]["rank"] for r in rows])
            safe = summarize_ranks([r[name]["worst"] for r in rows])["hit3"]
            print(
                f"{name:<9} {stats['candidate_recall']:>8.2%} {stats['hit1']:>7}"
                f" {stats['hit3']:>7} {safe:>8} {stats['mrr']:>8.4f}"
            )
        print("Original rank -> focused rank (- means absent)")
        for row in rows:
            if row["question"] != row["focused"] or row["original"] != row["rewrite"]:
                print(
                    f"  {row['original']['rank'] or '-'} -> {row['rewrite']['rank'] or '-'} | {row['focused']}"
                )


if __name__ == "__main__":
    run_cli(__doc__, measure, report)
