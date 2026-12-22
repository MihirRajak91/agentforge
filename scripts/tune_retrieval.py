"""Compare hybrid candidate depths and RRF smoothing on the labeled library queries."""

from collections.abc import Sequence
from itertools import product
from statistics import mean
from time import perf_counter

from app.rag.fusion import DEFAULT_RRF_K, FusedHit
from app.rag.hybrid import DEFAULT_CANDIDATES, HybridRetriever
from app.rag.qa import LIBRARY_SOURCE
from app.rag.store import MODEL_ID
from scripts.benchmark_retrieval import (
    CASES,
    Case,
    rank_of,
    run_cli,
    summarize_ranks,
    validated_targets,
)

GRID = tuple(product((1, 2, 3, 4, DEFAULT_CANDIDATES), (0, 5, DEFAULT_RRF_K)))
REPEATS = 3


def target_ranks(
    hits: Sequence[FusedHit], target: tuple[str, int]
) -> tuple[int | None, int | None]:
    """Return the actual rank and the rank if the target came last in its tie."""
    rank = rank_of(hits, target)
    if rank is None:
        return None, None
    score = hits[rank - 1].score
    return rank, sum(hit.score >= score for hit in hits)


async def measure(retriever: HybridRetriever, cases: Sequence[Case] = CASES) -> dict:
    chunks = retriever.index.documents
    targets = validated_targets(chunks, cases)
    timings = {setting: [] for setting in GRID}
    results = {setting: [] for setting in GRID}
    await retriever.search("library hours", limit=len(chunks))

    for i, (case, target) in enumerate(zip(cases, targets, strict=True)):
        ranks = {}
        for repeat in range(REPEATS):
            # Change the starting setting across both queries and repetitions.
            offset = (i + repeat * len(GRID) // REPEATS) % len(GRID)
            for candidates, k in GRID[offset:] + GRID[:offset]:
                setting = candidates, k
                start = perf_counter()
                # Keep fourth place visible to detect ties across the graph cutoff.
                hits = await retriever.search(
                    case.query, candidates=candidates, k=k, limit=len(chunks)
                )
                timings[setting].append((perf_counter() - start) * 1000)
                pair = target_ranks(hits, target)
                if ranks.setdefault(setting, pair) != pair:
                    raise ValueError(
                        f"Unstable rank or tie at {setting} for {case.query!r}"
                    )
        for setting, pair in ranks.items():
            results[setting].append(pair)

    rows = []
    for setting, pairs in results.items():
        candidates, k = setting
        rows.append(
            {
                "candidates": candidates,
                "rrf_k": k,
                "ranks": [rank for rank, _ in pairs],
                "worst_ranks": [worst for _, worst in pairs],
                "ms": round(mean(timings[setting]), 6),
            }
        )
    return {
        "source": LIBRARY_SOURCE,
        "model": MODEL_ID,
        "chunks": len(chunks),
        "queries": [case.query for case in cases],
        "repeats": REPEATS,
        "rows": rows,
    }


def summarize_candidates(ranks: Sequence[int | None]) -> dict:
    """Each query has one target. Ranks cover the full union before truncation."""
    stats = summarize_ranks(ranks)
    found = sum(rank is not None for rank in ranks)
    return {
        **stats,
        "candidate_recall": found / len(ranks),
        "missing": len(ranks) - found,
        "below_top3": found - stats["hit3"],
    }


def report(data: dict) -> None:
    count = len(data["queries"])
    print(
        f"{data['source']} | {data['chunks']} chunks | {count} queries"
        f" | {data['repeats']} timed runs per setting per query"
    )
    print("Safe counts include hits that survive any ordering of equal RRF scores.")
    print(
        "Depth is per retriever. Recall covers their union before the top-three cutoff."
    )
    print(
        "Missing and Below count targets absent from the union and ranked below third, respectively."
    )
    print(
        "Depth    k   Recall  Missing  Below   Hit@1   Safe@1   Hit@3   Safe@3      MRR   Mean ms"
    )
    for row in data["rows"]:
        stats = summarize_candidates(row["ranks"])
        safe = summarize_ranks(row["worst_ranks"])
        print(
            f"{row['candidates']:>5} {row['rrf_k']:>4}"
            f" {stats['candidate_recall']:>8.2%} {stats['missing']:>8} {stats['below_top3']:>6}"
            f" {stats['hit1']:>4}/{count}  {safe['hit1']:>4}/{count}"
            f" {stats['hit3']:>4}/{count}  {safe['hit3']:>4}/{count}"
            f"   {stats['mrr']:.4f}   {row['ms']:>7.3f}"
        )

    for row in data["rows"]:
        if (row["candidates"], row["rrf_k"]) != (DEFAULT_CANDIDATES, DEFAULT_RRF_K):
            continue
        print(f"Top-three misses at depth {DEFAULT_CANDIDATES}, k={DEFAULT_RRF_K}")
        for query, rank in zip(data["queries"], row["ranks"], strict=True):
            if rank is None:
                print(f"  Missing from both lists | {query}")
            elif rank > 3:
                print(f"  Fused rank {rank} | {query}")


if __name__ == "__main__":
    run_cli(__doc__, measure, report)
