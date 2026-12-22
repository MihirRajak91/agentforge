"""Compare cross-encoder inputs on fixed Python docstring candidates."""

import argparse
import asyncio
import json
from math import isfinite
from pathlib import Path

from app.rag.multi_query import candidate_pool
from app.rag.rerank import MODEL, REVISION
from app.rag.store import MODEL_ID
from scripts.benchmark_multi_query import CASES, collect
from scripts.benchmark_retrieval import summarize_ranks
from scripts.compare_queries import focus_query
from scripts.stdlib_search import SOURCE

MODES = ("original", "focused", "mean")
SLEEP = "asyncio.tasks.sleep"


def diagnose(encoder, hits, target, question):
    focused = focus_query(question)
    texts = [hit.document.page_content for hit in hits]
    scores = []
    for query in (question, focused):
        values = encoder.score(query, texts) if texts else []
        if len(values) != len(hits) or not all(map(isfinite, values)):
            raise ValueError("Expected one finite logit per passage")
        scores.append(values)
    passages = []
    for hit, a, b in zip(hits, *scores, strict=True):
        meta = hit.document.metadata
        passages.append(
            {
                "symbol": meta["symbol"],
                "chunk": meta["chunk_index"],
                "original": a,
                "focused": b,
                "mean": (a + b) / 2,
            }
        )
    ranks = {}
    for mode in MODES:
        ordered = sorted(passages, key=lambda p: p[mode], reverse=True)
        ranks[mode] = next(
            (i for i, p in enumerate(ordered, 1) if p["symbol"] == target), None
        )
    return {
        "question": question,
        "rewrite": focused,
        "target": target,
        "ranks": ranks,
        "passages": passages,
    }


async def measure(retriever, encoder):
    rows = []
    extra = {}
    for target, question in CASES:
        hits = await retriever.search(question, candidates=10, limit=10)
        rows.append(await asyncio.to_thread(diagnose, encoder, hits, target, question))
        if target == SLEEP:
            extra["without_gzip"] = await asyncio.to_thread(
                diagnose, encoder, hits, target, question.replace(" gzip ", " ")
            )
            larger = await retriever.search(question, candidates=20, limit=20)
            merged = await candidate_pool(retriever, question, focus_query(question))
            for name, pool in (("original20", larger), ("multi10", merged)):
                extra[name] = await asyncio.to_thread(
                    diagnose, encoder, pool, target, question
                )
    return {
        "source": SOURCE,
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "chunks": len(retriever.index.documents),
        "rows": rows,
        "sleep_controls": extra,
    }


def report(data):
    rows = data["rows"]
    print(f"{data['chunks']} passages | original top 10 | {len(rows)} questions")
    print("Target                         Original Focused Mean")
    for row in rows:
        print(f"{row['target']:30}", *(f"{row['ranks'][m] or '-':>6}" for m in MODES))
    for mode in MODES:
        stats = summarize_ranks([r["ranks"][mode] for r in rows])
        print(
            f"{mode} Hit@1 {stats['hit1']} Hit@3 {stats['hit3']} MRR {stats['mrr']:.4f}"
        )
    sleep = next(r for r in rows if r["target"] == SLEEP)
    print(sleep["question"], "->", sleep["rewrite"])
    print("Original Focused    Mean   Symbol (ordered by original logit)")
    for p in sorted(sleep["passages"], key=lambda p: p["original"], reverse=True):
        print(*(f"{p[m]:8.3f}" for m in MODES), p["symbol"], p["chunk"])
    for name, row in data["sleep_controls"].items():
        print(name, row["ranks"])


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
