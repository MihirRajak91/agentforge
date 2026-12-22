"""Compare retrieval rewriting and original-question reranking independently and together."""

import asyncio
from collections.abc import Sequence

from app.rag.fusion import DEFAULT_RRF_K
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.qa import LIBRARY_SOURCE
from app.rag.rerank import MODEL, REVISION, CrossEncoder
from app.rag.store import MODEL_ID
from scripts.benchmark_retrieval import CASES, Case, rank_of, run_cli, validated_targets
from scripts.compare_queries import focus_query
from scripts.tune_retrieval import summarize_candidates

STRATEGIES = ("hybrid", "rewrite", "rerank", "both")


async def measure(retriever: HybridRetriever, cases: Sequence[Case] = CASES) -> dict:
    chunks = retriever.index.documents
    targets = validated_targets(chunks, cases)
    encoder = await asyncio.to_thread(CrossEncoder)
    rows = []
    for depth in (2, DEFAULT_CANDIDATES):
        for case, target in zip(cases, targets, strict=True):
            focused = focus_query(case.query)
            ranks = {}
            for query, plain, scored in (
                (case.query, "hybrid", "rerank"),
                (focused, "rewrite", "both"),
            ):
                hits = await retriever.search(
                    query, candidates=depth, k=DEFAULT_RRF_K, limit=len(chunks)
                )
                ranks[plain] = rank_of(hits, target)
                # Change only the retrieval query. Score before the top-three cutoff.
                ordered = await asyncio.to_thread(encoder.rerank, case.query, hits)
                ranks[scored] = rank_of(ordered, target)
            rows.append(
                dict(depth=depth, question=case.query, focused=focused, **ranks)
            )
    return {
        "source": LIBRARY_SOURCE,
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "chunks": len(chunks),
        "rrf_k": DEFAULT_RRF_K,
        "rows": rows,
    }


def report(data: dict) -> None:
    print(f"{data['source']} | {data['chunks']} chunks | RRF k={data['rrf_k']}")
    for depth in sorted({r["depth"] for r in data["rows"]}):
        rows = [r for r in data["rows"] if r["depth"] == depth]
        print(f"\nDepth {depth} per method | {len(rows)} questions")
        print("Strategy      Recall   Hit@1   Hit@3      MRR")
        for name in STRATEGIES:
            stats = summarize_candidates([r[name] for r in rows])
            print(
                f"{name:<11} {stats['candidate_recall']:>8.2%} {stats['hit1']:>7}"
                f" {stats['hit3']:>7} {stats['mrr']:>8.4f}"
            )
        print("Changed ranks (- means absent)")
        print(" ".join(f"{name:>7}" for name in STRATEGIES))
        for row in rows:
            ranks = [row[name] for name in STRATEGIES]
            if len(set(ranks)) > 1:
                print(" ".join(f"{rank or '-':>7}" for rank in ranks), row["question"])


if __name__ == "__main__":
    run_cli(__doc__, measure, report)
