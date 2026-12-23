"""Measure first-evidence ranks and a separate local abstention rule."""

import argparse
import asyncio
import json
from math import isfinite
from pathlib import Path

from app.rag.fusion import DEFAULT_RRF_K
from app.rag.hybrid import DEFAULT_CANDIDATES
from app.rag.rerank import MODEL, REVISION
from app.rag.store import MODEL_ID
from scripts.benchmark_multi_query import collect
from scripts.benchmark_retrieval import summarize_ranks
from scripts.golden_queries import GOLDEN, label_queries
from scripts.stdlib_search import SOURCE

DEPTH = 10


async def measure(retriever, encoder, cases=None):
    if cases is None:
        cases = json.loads(GOLDEN.read_text(encoding="utf-8"))
    documents = retriever.index.documents
    labels = label_queries(cases, documents)
    rows = []
    for case in cases:
        question = case["question"]
        hits = await retriever.search(
            question, candidates=DEFAULT_CANDIDATES, limit=DEPTH
        )
        docs = [hit.document for hit in hits]
        scores = (
            await asyncio.to_thread(
                encoder.score, question, [d.page_content for d in docs]
            )
            if docs
            else []
        )
        if not all(map(isfinite, scores)):
            raise ValueError("Nonfinite reranker score")
        targets = labels[case["id"]]
        rows.append(
            {
                "id": case["id"],
                "question": question,
                "targets": sorted(targets) if targets is not None else None,
                "hybrid": [
                    {
                        "chunk": doc.metadata["chunk_index"],
                        "symbol": doc.metadata["symbol"],
                        "logit": score,
                    }
                    for doc, score in zip(docs, scores, strict=True)
                ],
            }
        )
    return {
        "source": SOURCE,
        "chunks": len(documents),
        "model": MODEL_ID,
        "reranker": f"{MODEL}@{REVISION}",
        "candidates": DEFAULT_CANDIDATES,
        "rrf_k": DEFAULT_RRF_K,
        "depth": DEPTH,
        "rows": rows,
    }


def first_rank(passages, targets):
    return next((i for i, p in enumerate(passages, 1) if p["chunk"] in targets), None)


def report(data):
    print(
        f"{data['source']} | {data['chunks']} passages | first evidence rank (- = miss, n/a = no target)"
    )
    print("Question               Hybrid Reranked   Local rule   Top reranked symbol")
    ranks = {"Hybrid": [], "Reranked": []}
    abstentions = []
    refusals = 0
    for row in data["rows"]:
        hybrid = row["hybrid"]
        reranked = sorted(hybrid, key=lambda p: p["logit"], reverse=True)
        top = reranked[0] if reranked else None
        abstain = top is None or top["logit"] <= 0
        targets = row["targets"]
        if targets is None:
            abstentions.append(abstain)
            before = after = "n/a"
        else:
            before = first_rank(hybrid, targets)
            after = first_rank(reranked, targets)
            ranks["Hybrid"].append(before)
            ranks["Reranked"].append(after)
            refusals += abstain
        print(
            f"{row['id']:22} {before or '-':>6} {after or '-':>8}"
            f"   {'abstain' if abstain else 'allow':10}   {top['symbol'] if top else '-'}"
        )

    count = len(ranks["Hybrid"])
    depth = data["depth"]
    for method, values in ranks.items():
        if not values:
            continue
        stats = summarize_ranks(values)
        found = count - values.count(None)
        print(
            f"{method:10} Hit@1 {stats['hit1']}/{count} | Hit@3 {stats['hit3']}/{count}"
            f" | Hit@{depth} {found}/{count} | MRR@{depth} {stats['mrr']:.4f}"
        )
    print(
        f"Local rule (top logit > 0 to allow) | correct abstentions {sum(abstentions)}/{len(abstentions)}"
        f" | refusals on answerable questions {refusals}/{count}"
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
