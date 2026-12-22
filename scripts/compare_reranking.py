"""Compare RRF and a local cross-encoder on identical original-query candidates."""

import asyncio
from collections.abc import Sequence
from statistics import mean
from time import perf_counter

from app.rag.fusion import DEFAULT_RRF_K
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.qa import LIBRARY_SOURCE
from app.rag.rerank import MODEL, REVISION, CrossEncoder
from app.rag.store import MODEL_ID
from scripts.benchmark_retrieval import CASES, Case, rank_of, run_cli, validated_targets
from scripts.tune_retrieval import summarize_candidates


async def measure(retriever: HybridRetriever, cases: Sequence[Case] = CASES) -> dict:
    chunks = retriever.index.documents
    targets = validated_targets(chunks, cases)
    encoder = await asyncio.to_thread(CrossEncoder)
    rows = []
    for case, target in zip(cases, targets, strict=True):
        # A chunk present in either list must be eligible for promotion.
        hits = await retriever.search(case.query, limit=2 * DEFAULT_CANDIDATES)
        if not rows:
            await asyncio.to_thread(encoder.rerank, case.query, hits)
        start = perf_counter()
        ordered = await asyncio.to_thread(encoder.rerank, case.query, hits)
        elapsed = (perf_counter() - start) * 1000
        rows.append(
            {
                "query": case.query,
                "pool": len(hits),
                "rrf": rank_of(hits, target),
                "reranked": rank_of(ordered, target),
                "ms": round(elapsed, 3),
            }
        )
    return {
        "source": LIBRARY_SOURCE,
        "chunks": len(chunks),
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "candidates": DEFAULT_CANDIDATES,
        "rrf_k": DEFAULT_RRF_K,
        "rows": rows,
    }


def report(data: dict) -> None:
    rows = data["rows"]
    print(
        f"{len(rows)} original questions | {data['chunks']} chunks | {data['reranker']}"
    )
    print("Pool   RRF   Reranked    Query")
    for r in rows:
        print(
            f"{r['pool']:>4} {r['rrf'] or '-':>5} {r['reranked'] or '-':>10}    {r['query']}"
        )
    print("Method       Recall   Hit@1   Hit@3      MRR")
    for name in ("rrf", "reranked"):
        stats = summarize_candidates([r[name] for r in rows])
        print(
            f"{name:<10} {stats['candidate_recall']:>8.2%} {stats['hit1']:>7} {stats['hit3']:>7} {stats['mrr']:>8.4f}"
        )
    print(
        f"Mean added time per query after warm-up {mean(r['ms'] for r in rows):.2f} ms"
    )


if __name__ == "__main__":
    run_cli(__doc__, measure, report)
