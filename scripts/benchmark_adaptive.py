"""Measure selective second-pass reranking on fixed standard library candidates."""

import argparse
import asyncio
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from app.rag.rerank import MODEL, REVISION
from app.rag.store import MODEL_ID
from scripts.benchmark_multi_query import CASES, collect, rank
from scripts.benchmark_retrieval import summarize_ranks
from scripts.compare_queries import focus_query
from scripts.stdlib_search import SOURCE

MODES = ("once", "twice", "adaptive")
THRESHOLD = 1.0


def rerank(encoder, question, hits, mode):
    """Decide from the original scores alone, without access to relevance labels."""
    if mode not in MODES:
        raise ValueError("Unknown policy")
    texts = [hit.document.page_content for hit in hits]

    def score(query):
        values = encoder.score(query, texts) if texts else []
        if len(values) != len(texts) or not all(map(isfinite, values)):
            raise ValueError("Expected one finite logit per passage")
        return values

    scores = score(question)
    order = sorted(scores, reverse=True)
    gap = order[2] - order[3] if len(order) >= 4 else None
    trigger = mode == "twice" or (
        mode == "adaptive" and gap is not None and gap < THRESHOLD
    )
    focused = focus_query(question) if trigger and texts else question
    second = focused != question
    if second:
        scores = [(a + b) / 2 for a, b in zip(scores, score(focused), strict=True)]
    indexes = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    return [hits[i] for i in indexes], gap, second


def time_policies(encoder, question, hits):
    samples = {m: [] for m in MODES}
    results = {}
    # Each policy occupies each timing position once on the same passages.
    for i in range(len(MODES)):
        for mode in MODES[i:] + MODES[:i]:
            start = perf_counter()
            ordered, gap, second = rerank(encoder, question, hits, mode)
            samples[mode].append(round(1000 * (perf_counter() - start), 3))
            result = (ordered, gap, second)
            if results.setdefault(mode, result) != result:
                raise ValueError(f"Unstable {mode} result")
    return results, samples


async def measure(retriever, encoder):
    rows = []
    for target, question in CASES:
        hits = await retriever.search(question, candidates=10, limit=10)
        if not hits:
            raise ValueError("Check the Python standard library index")
        results, samples = await asyncio.to_thread(
            time_policies, encoder, question, hits
        )
        row = {
            "target": target,
            "question": question,
            "rewrite": focus_query(question),
            "chunks": [h.document.metadata["chunk_index"] for h in hits],
            "gap": results["once"][1],
        }
        for mode, (ordered, _, second) in results.items():
            row[mode] = {
                "rank": rank(ordered, target),
                "second": second,
                "ms": samples[mode],
            }
        rows.append(row)
    return {
        "source": SOURCE,
        "chunks": len(retriever.index.documents),
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "threshold": THRESHOLD,
        "rows": rows,
    }


def report(data):
    rows = data["rows"]
    print(
        f"{data['chunks']} passages | {len(rows)} questions | rank 3-4 gap < {data['threshold']}"
    )
    print("Target                         Gap  Second   Once  Twice Adaptive")
    for row in rows:
        gap = "-" if row["gap"] is None else f"{row['gap']:.3f}"
        print(
            f"{row['target']:28} {gap:>6} {row['adaptive']['second']!s:>6}",
            *(f"{row[m]['rank'] or '-':>6}" for m in MODES),
        )
    print("Policy    Hit@1 Hit@3    MRR    Second passes    Pairs  Mean rerank ms")
    for mode in MODES:
        stats = summarize_ranks([r[mode]["rank"] for r in rows])
        count = sum(r[mode]["second"] for r in rows)
        pairs = sum(len(r["chunks"]) * (1 + r[mode]["second"]) for r in rows)
        ms = mean(median(r[mode]["ms"]) for r in rows)
        print(
            f"{mode:9} {stats['hit1']:5} {stats['hit3']:5} {stats['mrr']:.4f} {count:4}/{len(rows)} {count / len(rows):7.2%} {pairs:7} {ms:12.1f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path)
    group.add_argument("--replay", type=Path)
    args = parser.parse_args()
    data = (
        json.loads(args.replay.read_text(encoding="utf-8"))
        if args.replay
        else asyncio.run(collect(measure))
    )
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    report(data)
